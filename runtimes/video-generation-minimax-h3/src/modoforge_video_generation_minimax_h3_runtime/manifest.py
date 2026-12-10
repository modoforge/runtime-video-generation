"""Provider, model, weight-component, LoRA catalogue and model-scan declarations for MiniMax-H3.

Two providers, one per pipeline. ``minimax-h3`` runs MiniMaxAI's pipeline: Euler over the step
count a request asks for, with optional distilled adapters that supply recommended defaults. ``minimax-h3-pika-flex`` runs Pika's pipeline: its own
adapter on a fixed six-step stochastic schedule and bucket canvases.

A model is a network: one of the two transformer partitions (``fl2va`` for text and keyframes,
``ref2va`` for references), official or in Comfy-Org's pruned form, or Sulphur-3, SulphurAI's
finetune of the keyframe partition, which exists in the pruned form only. It is assembled from
components: its ``component_options`` map the weight options to the transformer and conditioner
files they select, and ``sampler_preset`` to the sampler adapter.

The official transformers and the bf16 conditioner are MiniMaxAI's diffusers / transformers
shards; the pruned transformers and the quantized conditioners are Comfy-Org's single-file
checkpoints in ComfyUI's ``comfy_quant`` layout (AdaLN curve form, comfy-kitchen kernels), and
SulphurAI publishes Sulphur-3 in that layout as well.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.components import ComponentCatalog, component_roles
from modoforge_runtime_common.lora import LoraRecord, LoraSource
from modoforge_runtime_common.memory_plan import (
    DEMAND_CLAIM,
    DEMAND_WHOLE,
    DEMAND_YIELD,
    MIB,
    PLAN_LEVELS,
    Unit,
    declared_unit,
    plan_requirements,
    stack_memory,
)
from modoforge_runtime_common.model_scan import ModelScanRule
from modoforge_runtime_protocol.components import option_choices, option_keys, resolve_components

KIND = "video-generation"
PROVIDER_BASE = "minimax-h3"
PROVIDER_PIKA = "minimax-h3-pika-flex"
PROVIDER_NAMES = (PROVIDER_BASE, PROVIDER_PIKA)

WORKFLOW_FL2VA = "fl2va"
WORKFLOW_REF2VA = "ref2va"
WORKFLOWS = (WORKFLOW_FL2VA, WORKFLOW_REF2VA)

BASE_REPO = "MiniMaxAI/MiniMax-H3"
BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
BASE_SOURCE = f"https://huggingface.co/{BASE_REPO}/tree/{BASE_REVISION}"
BASE_LICENSE = "MiniMax-H3-Community-License"
BASE_LICENSE_SOURCE = f"https://huggingface.co/{BASE_REPO}/blob/{BASE_REVISION}/LICENSE"
# Comfy-Org's redistribution: pruned (AdaLN curve) transformers in bf16 / INT8 ConvRot / W6A8 / FP8 and
# quantized conditioners truncated to 50 decoder layers, all as single safetensors in ComfyUI layout.
# The bf16 conditioner is always the official shards (see ``text_encoder-bf16``), never a repack.
COMFY_REPO = "Comfy-Org/MiniMax-H3"
COMFY_REVISION = "54472221d27c695fca9621b0c3ed52f06c4af707"
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
TURBO_REVISION = "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e"
PIKA_TURBO_REPO = "Pika-Labs/Pika-H3-Flex-Turbo-LoRA"
PIKA_TURBO_REVISION = "dcacd93a50f714ba1cd61c7ca2cc5f65e9a1ec60"
FUSION_REPO = "lightx2v/Minimax-H3-Turbo-Fusion"
FUSION_REVISION = "660ce29d8082a504bc14bf6b7299e60441c05633"
PIKA_REPO = "Pika-Labs/Pika-H3-Flex"
PIKA_REVISION = "3ff166447d5edb1406107ab8370c42000ce173e4"
# SulphurAI's finetune of the keyframe partition under the same license: pruned single files in Comfy-Org's layout.
SULPHUR_REPO = "SulphurAI/Sulphur-3"
SULPHUR_REVISION = "988224b9913740d60ee54b5a53c7a892467edc76"
SULPHUR_SOURCE = f"https://huggingface.co/{SULPHUR_REPO}/tree/{SULPHUR_REVISION}"
FAL_REALISM_REPO = "fal/MiniMax-H3-Realism-People-LoRA"
FAL_REALISM_REVISION = "039cc8579d7aa357a882d7f4111b25da4f72dccc"

LORAS_DIRNAME = "loras"

FORMAT_DIFFUSERS = "diffusers"
FORMAT_COMFY = "comfy"
FORMAT_PEFT = "peft"
QUANT_INT8 = "int8_convrot"
QUANT_W6A8 = "w6a8"
QUANT_W4A8 = "w4a8"
QUANT_FP8 = "fp8_scaled"
QUANT_NVFP4_AWQ = "nvfp4_awq"
# Comfy-Org's AdaLN curve: rank 8 over 1025 grid rows, read from the checkpoint at load time.
COMFY_ADALN_CURVE = {"rank": 8, "grid": 1025}

# Model evaluations of the minimax-h3 sampler without a Turbo adapter.
DEFAULT_INFERENCE_STEPS = 50
INFERENCE_STEP_RANGE = (1, 100)
# Timesteps of the Pika H3 Flex schedule: six model evaluations.
PIKA_DENOISING_STEP_LIST = (1000, 750, 500, 250, 100, 40, 0)

# Plan levels of a component that only runs whole.
WHOLE_PLANS = PLAN_LEVELS[:2]
# How each unit competes for the device (``memory_plan`` demands).
UNIT_DEMANDS = {
    "text_encoder": DEMAND_YIELD, "transformer": DEMAND_CLAIM, "vae": DEMAND_WHOLE, "audio_vae": DEMAND_WHOLE,
}
# Activation estimates: device memory a phase reserves beyond its weights, profiled on a 24 GB RTX 3090 Ti (Turbo
# adapter, 480x832 to 768x1344, 124 to 345 frames). Denoising grows with the pixels of every frame over a fixed
# share. Decoding holds the working set of one fixed-length clip, which follows the canvas, and the decoded video,
# which follows every frame; float32, the precision the official networks decode in, takes more of both than bf16.
TRANSFORMER_ACTIVATION = {"activation_mib": 1024, "activation_per_frame_pixel": 70}
TEXT_ENCODER_ACTIVATION = {"activation_mib": 1024}
VAE_ACTIVATION = {"activation_per_pixel": 3500, "activation_per_frame_pixel": 53}
VAE_BF16_ACTIVATION = {"activation_per_pixel": 1500, "activation_per_frame_pixel": 43}
AUDIO_VAE_ACTIVATION = {"activation_mib": 1024}
# The request each model's requirements are derived for and a server is admitted on at startup: the smallest
# standard clip (480p 16:9, 5 s). Every request is then admitted on its own canvas and length.
REFERENCE_PIXELS = 832 * 480
REFERENCE_FRAMES = 124
# Loaded sizes in MiB as ``scripts/validate_memory_manifest.py --print`` reports them:
# (trunk, blocks, largest block, all blocks). Transformers by (pruned, precision), conditioners by precision.
TRANSFORMER_MEMORY = {
    (False, "bf16"): (1644, 50, 1232, 61567), (True, "bf16"): (1529, 50, 737, 36835),
    (True, "int8"): (1529, 50, 370, 18471), (True, "w6a8"): (794, 50, 290, 14452),
    (True, "fp8"): (1529, 50, 370, 18460), (True, "w4a8"): (473, 50, 209, 10432),
}
TEXT_ENCODER_MEMORY = {
    "bf16": (2620, 50, 931, 46502), "int8": (2620, 50, 466, 23265), "nvfp4": (2620, 50, 262, 13083),
}


def shard_files(prefix: str, total: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index:05d}-of-{total:05d}.safetensors" for index in range(1, total + 1))


def source(repo: str, revision: str, subfolder: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {"repo": repo, "revision": revision, "subfolder": subfolder, "files": files}


def comfy_file(subfolder: str, filename: str) -> dict[str, Any]:
    """One file of Comfy-Org's redistribution."""
    return source(COMFY_REPO, COMFY_REVISION, subfolder, (filename,))


def pinned_file(repo: str, revision: str, path: str, sha256: str) -> dict[str, Any]:
    """One file of a third-party repository, refused when a download differs from its digest."""
    subfolder, _, filename = path.rpartition("/")
    return {**source(repo, revision, subfolder, (filename,)), "sha256": {filename: sha256}}


def transformer_memory(pruned: bool, precision: str) -> dict[str, Any]:
    sizes = TRANSFORMER_MEMORY[pruned, precision]
    return {"memory_plans": PLAN_LEVELS, "memory": stack_memory(*sizes, **TRANSFORMER_ACTIVATION)}


def text_encoder_memory(precision: str) -> dict[str, Any]:
    sizes = TEXT_ENCODER_MEMORY[precision]
    return {"memory_plans": PLAN_LEVELS, "memory": stack_memory(*sizes, **TEXT_ENCODER_ACTIVATION)}


def official_transformer(workflow: str, subfolder: str) -> dict[str, Any]:
    """MiniMaxAI's transformer of one partition as diffusers shards."""
    return {
        "kind": "transformer", "workflow": workflow, "pruned": False, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 66.3, "license": BASE_LICENSE, **transformer_memory(False, "bf16"),
        "sources": (source(BASE_REPO, BASE_REVISION, subfolder, TRANSFORMER_FILES),),
    }


def comfy_transformer(
    workflow: str, precision: str, weights: dict[str, Any], size_gb: float, quantization: str | None,
) -> dict[str, Any]:
    """A ComfyUI-layout pruned DiT: the one safetensors file of ``weights``, which also declares its AdaLN curve."""
    spec: dict[str, Any] = {
        "kind": "transformer", "workflow": workflow, "pruned": True, "precision": precision, "format": FORMAT_COMFY,
        "size_gb": size_gb, "license": BASE_LICENSE, **transformer_memory(True, precision),
        "sources": (weights,),
    }
    if quantization is not None:
        spec["quantization"] = quantization
    return spec


def comfy_text_encoder(precision: str, filename: str, size_gb: float, quantization: str) -> dict[str, Any]:
    """A ComfyUI-layout conditioner cut at decoder layer 50, rebuilt from ``text_encoder-config``."""
    return {
        "kind": "text_encoder", "precision": precision, "format": FORMAT_COMFY, "quantization": quantization,
        "size_gb": size_gb, "license": BASE_LICENSE, **text_encoder_memory(precision),
        "sources": (comfy_file("text_encoders", filename),),
    }


def sampler_adapter(
    preset: str, workflow: str, steps: int, repo: str, revision: str, path: str, sha256: str, size_gb: float,
    *, sigma_shift: tuple[float, float] | None = None, layout: str = FORMAT_PEFT, pruned: bool | None = None,
) -> dict[str, Any]:
    """One pinned sampler weight file and the defaults used when it is selected."""
    spec: dict[str, Any] = {
        "kind": "sampler_adapter", "workflow": workflow, "preset": preset, "steps": steps, "format": layout,
        "size_gb": size_gb, "license": BASE_LICENSE,
        "sources": (pinned_file(repo, revision, path, sha256),),
    }
    if pruned is not None:
        spec["pruned"] = pruned
    if sigma_shift is not None:
        spec["sigma_shift"] = {"video": sigma_shift[0], "audio": sigma_shift[1]}
    return spec


TRANSFORMER_FILES = (
    "config.json", "diffusion_pytorch_model.safetensors.index.json",
    *shard_files("diffusion_pytorch_model", 14),
)
TEXT_ENCODER_FILES = (
    "config.json", "model.safetensors.index.json",
    *shard_files("model", 14),
)
TEXT_ENCODER_CONFIG_FILES = ("config.json",)
VAE_FILES = (
    "config.json", "diffusion_pytorch_model.safetensors.index.json",
    *shard_files("diffusion_pytorch_model", 3),
)
AUDIO_VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
PROCESSOR_FILES = ("preprocessor_config.json",)
SCHEDULER_FILES = ("scheduler_config.json",)
PIPELINE_INDEX_FILES = ("model_index.json", "modular_model_index.json")
PIKA_PIPELINE_INDEX_FILES = ("modular_model_index.json",)

# Every component lists its files explicitly; a component is complete when all of them are present.
COMPONENTS: dict[str, dict[str, Any]] = {
    "transformer-fl2va-bf16": official_transformer(WORKFLOW_FL2VA, "transformer"),
    "transformer-fl2va-comfy-bf16": comfy_transformer(
        WORKFLOW_FL2VA, "bf16", comfy_file("diffusion_models", "minimax_h3_fl2va_pruned_bf16.safetensors"), 40.2, None,
    ),
    "transformer-fl2va-comfy-int8": comfy_transformer(
        WORKFLOW_FL2VA, "int8", comfy_file("diffusion_models", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
        21.0, QUANT_INT8,
    ),
    "transformer-fl2va-comfy-w6a8": comfy_transformer(
        WORKFLOW_FL2VA, "w6a8", comfy_file("diffusion_models", "minimax_h3_fl2va_pruned_w6a8.safetensors"), 16.0, QUANT_W6A8,
    ),
    # FP8 tensor-core kernels need Ada/Hopper/Blackwell (sm89+); elsewhere the weights dequantize per matmul.
    "transformer-fl2va-comfy-fp8": comfy_transformer(
        WORKFLOW_FL2VA, "fp8", comfy_file("diffusion_models", "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"),
        21.0, QUANT_FP8,
    ),
    # Sulphur-3 as SulphurAI recommends it, its RL adapter merged in; the W4A8 file names its quantized modules
    # in the safetensors header.
    "transformer-fl2va-sulphur3-bf16": comfy_transformer(
        WORKFLOW_FL2VA, "bf16",
        pinned_file(
            SULPHUR_REPO, SULPHUR_REVISION, "s3.safetensors",
            "410bfffc7dd999a56dbabad5c2801bd67bcdc81557abfff513155b332d8c0a64",
        ),
        40.2, None,
    ),
    "transformer-fl2va-sulphur3-w4a8": comfy_transformer(
        WORKFLOW_FL2VA, "w4a8",
        pinned_file(
            SULPHUR_REPO, SULPHUR_REVISION, "quantized/s3_w4a8.safetensors",
            "6c496c746d380bc371e5b9ef0c81cbea4f107e8fba1ac3f6b7d821c4e96e9ae0",
        ),
        11.4, QUANT_W4A8,
    ),
    "transformer-ref2va-bf16": official_transformer(WORKFLOW_REF2VA, "transformer_ref"),
    "transformer-ref2va-comfy-bf16": comfy_transformer(
        WORKFLOW_REF2VA, "bf16", comfy_file("diffusion_models", "minimax_h3_ref2va_pruned_bf16.safetensors"), 40.2, None,
    ),
    "transformer-ref2va-comfy-int8": comfy_transformer(
        WORKFLOW_REF2VA, "int8", comfy_file("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
        21.0, QUANT_INT8,
    ),
    "transformer-ref2va-comfy-w6a8": comfy_transformer(
        WORKFLOW_REF2VA, "w6a8", comfy_file("diffusion_models", "minimax_h3_ref2va_pruned_w6a8.safetensors"), 16.0, QUANT_W6A8,
    ),
    "transformer-ref2va-comfy-fp8": comfy_transformer(
        WORKFLOW_REF2VA, "fp8", comfy_file("diffusion_models", "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"),
        21.0, QUANT_FP8,
    ),
    # Official bf16 conditioner (Qwen3-VL-32B, 64 layers). The loader reads only layers 0-49, the
    # embeddings and the vision tower (MiniMax-H3 taps ``hidden_states[50]``); Comfy-Org's pre-cut
    # bf16 file would hold the same tensors from a second source and is deliberately not a component.
    "text_encoder-bf16": {
        "kind": "text_encoder", "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 66.7, "license": BASE_LICENSE, **text_encoder_memory("bf16"),
        "sources": (source(BASE_REPO, BASE_REVISION, "text_encoder", TEXT_ENCODER_FILES),),
    },
    "text_encoder-comfy-int8": comfy_text_encoder(
        "int8", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27.1, QUANT_INT8,
    ),
    # AWQ-calibrated NVFP4 flagged weight-only by Comfy-Org: dequantized inside every matmul, so any GPU runs it.
    "text_encoder-comfy-nvfp4": comfy_text_encoder(
        "nvfp4", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15.7, QUANT_NVFP4_AWQ,
    ),
    # Qwen3-VL architecture config every conditioner checkpoint is rebuilt from (shared by all models).
    "text_encoder-config": {
        "kind": "text_encoder_config", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "text_encoder", TEXT_ENCODER_CONFIG_FILES),),
    },
    # lightx2v Turbo: the latest adapter of each partition and step count, with the video and audio sigma shift its
    # authors recommend. Keyframe 4-step v1.3 and 8-step v1.1, reference 4-step v1.0 and 8-step v1.1 (all 768p).
    "sampler_adapter-turbo-fl2va-4step": sampler_adapter(
        "lightx2v-turbo-4step", WORKFLOW_FL2VA, 4, TURBO_REPO, TURBO_REVISION, "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b", 1.4, sigma_shift=(6.0, 3.0),
    ),
    "sampler_adapter-turbo-fl2va-8step": sampler_adapter(
        "lightx2v-turbo-8step", WORKFLOW_FL2VA, 8, TURBO_REPO, TURBO_REVISION, "minimax_h3_fl2v_turbo_8step_v1.1_768p_bf16.safetensors",
        "fb41185df94bf01f9ac1aeedc2f07e5f748da3b237d18a16f5b3f5960839fdab", 1.4, sigma_shift=(6.0, 3.0), pruned=True,
    ),
    # Keyframe 8-step v1.2 also adapts the AdaLN projections, which only an official network holds at full width.
    "sampler_adapter-turbo-fl2va-8step-adaln": sampler_adapter(
        "lightx2v-turbo-8step", WORKFLOW_FL2VA, 8, TURBO_REPO, TURBO_REVISION, "minimax_h3_fl2v_turbo_8step_v1.2_768p_bf16.safetensors",
        "4c94278f9207209c193efd489e89c992d225e3fb3986c3658cf992c1e51f7b39", 1.5, sigma_shift=(12.0, 3.0), pruned=False,
    ),
    "sampler_adapter-turbo-ref2va-4step": sampler_adapter(
        "lightx2v-turbo-4step", WORKFLOW_REF2VA, 4, TURBO_REPO, TURBO_REVISION, "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
        "e470d3043fb3b8b4f8f77be39e3498071d18f09fd8658150eeb5bc6bb9a32d43", 1.4, sigma_shift=(12.0, 3.0),
    ),
    "sampler_adapter-turbo-ref2va-8step": sampler_adapter(
        "lightx2v-turbo-8step", WORKFLOW_REF2VA, 8, TURBO_REPO, TURBO_REVISION, "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors",
        "46c64fc94509489f18dd1f545172e30c8df7d4cc50a30e96744409b4288c937d", 1.4, sigma_shift=(12.0, 3.0),
    ),
    "sampler_adapter-pika-turbo-2step-draft-ref2va": sampler_adapter(
        "pika-turbo-2step-draft", WORKFLOW_REF2VA, 2, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_2step_draft_ref2va.safetensors",
        "2b492374a8407afa95f3cdff92e8b8ccd1fff7139ac13ffd6a987d33cd81e341", 3.91,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-4step-full-fl2va": sampler_adapter(
        "pika-turbo-4step-full", WORKFLOW_FL2VA, 4, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_4step_fl2va.safetensors",
        "8b0b5d2c53e435e637ed80afeff540135b90603ae53906f6aa8e66066776179d", 3.91,
        sigma_shift=(6.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-4step-lite-fl2va": sampler_adapter(
        "pika-turbo-4step-lite", WORKFLOW_FL2VA, 4, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors",
        "7c60a2ff31f7f56c1f59020c2441fa0532c7b3fd8a510fbd0f806327021f5367", 0.31,
        sigma_shift=(6.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-4step-full-ref2va": sampler_adapter(
        "pika-turbo-4step-full", WORKFLOW_REF2VA, 4, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_4step_ref2va.safetensors",
        "7f4ddf47ab9966059d9d3f886603f00ee44c0e309e71edf585ac7cbc33af2ee5", 3.91,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-4step-lite-ref2va": sampler_adapter(
        "pika-turbo-4step-lite", WORKFLOW_REF2VA, 4, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors",
        "c9482ccfffd2580b57a0b994035a94379afa97bc97dc0b05b5753e8ab906b9bd", 0.31,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-8step-hd-fl2va": sampler_adapter(
        "pika-turbo-8step-hd", WORKFLOW_FL2VA, 8, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_8step_hd_fl2va.safetensors",
        "32b768283ff3e0e1a195dca6537774e71f7cc376ef7116962f40b7a7af2d2ce2", 3.91,
        sigma_shift=(6.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-pika-turbo-8step-hd-ref2va": sampler_adapter(
        "pika-turbo-8step-hd", WORKFLOW_REF2VA, 8, PIKA_TURBO_REPO, PIKA_TURBO_REVISION,
        "pika_h3_flex_turbo_8step_hd_ref2va.safetensors",
        "dfe46d972408d1094053ff1f30c720bf16176ec334962009767ab0fff29e6de2", 3.91,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY,
    ),
    "sampler_adapter-lightx2v-fusion-4step-full-ref2va": sampler_adapter(
        "lightx2v-fusion-4step-full", WORKFLOW_REF2VA, 4, FUSION_REPO, FUSION_REVISION,
        "minimax_h3_ref2v_turbo_fusion_4step_v1.0.safetensors",
        "7b17448dfa7645bac7d0cc4048019e0be9b39c5a687cc91a02db680dc9d99018", 3.78,
        sigma_shift=(12.0, 3.0), pruned=False,
    ),
    "sampler_adapter-lightx2v-fusion-4step-lite-ref2va": sampler_adapter(
        "lightx2v-fusion-4step-lite", WORKFLOW_REF2VA, 4, FUSION_REPO, FUSION_REVISION,
        "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32.safetensors",
        "a6000c4dcf11fd691fcb139f3b7b85bec6c972579829140413ed8c7fd850bfad", 0.67,
        sigma_shift=(12.0, 3.0), pruned=False,
    ),
    "sampler_adapter-lightx2v-fusion-8step-full-ref2va": sampler_adapter(
        "lightx2v-fusion-8step-full", WORKFLOW_REF2VA, 8, FUSION_REPO, FUSION_REVISION,
        "minimax_h3_ref2v_turbo_fusion_8step_v1.0.safetensors",
        "d199f017c340e78c11ad5c1d089e0c12d9216832279794bbb284a9c12d318e15", 3.78,
        sigma_shift=(12.0, 3.0), pruned=False,
    ),
    "sampler_adapter-lightx2v-fusion-8step-lite-ref2va": sampler_adapter(
        "lightx2v-fusion-8step-lite", WORKFLOW_REF2VA, 8, FUSION_REPO, FUSION_REVISION,
        "minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32.safetensors",
        "e3f198fca517b61440db6c5ce4f2c3f943132787cfd2125188c152cfc02b0b92", 0.67,
        sigma_shift=(12.0, 3.0), pruned=False,
    ),
    "sampler_adapter-lightx2v-fusion-4step-lite-ref2va-pruned": sampler_adapter(
        "lightx2v-fusion-4step-lite", WORKFLOW_REF2VA, 4, FUSION_REPO, FUSION_REVISION,
        "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
        "fc088567ba9452137a3d91007b92aa2e045bfe79325f881f8da50d74a620df81", 0.82,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY, pruned=True,
    ),
    "sampler_adapter-lightx2v-fusion-4step-full-ref2va-pruned": sampler_adapter(
        "lightx2v-fusion-4step-full", WORKFLOW_REF2VA, 4, FUSION_REPO, FUSION_REVISION,
        "pruned/minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors",
        "86449d1d3604d6e0562bdf059b9225ca0bb07b69ca1f595e86f72647e51860cc", 5.22,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY, pruned=True,
    ),
    "sampler_adapter-lightx2v-fusion-8step-lite-ref2va-pruned": sampler_adapter(
        "lightx2v-fusion-8step-lite", WORKFLOW_REF2VA, 8, FUSION_REPO, FUSION_REVISION,
        "pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_lite_r32_pruned_comfyui.safetensors",
        "425d1c1c105effdb04c360a235710d36e6cf0680b51d40c132d48f8ad422ef72", 0.82,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY, pruned=True,
    ),
    "sampler_adapter-lightx2v-fusion-8step-full-ref2va-pruned": sampler_adapter(
        "lightx2v-fusion-8step-full", WORKFLOW_REF2VA, 8, FUSION_REPO, FUSION_REVISION,
        "pruned/minimax_h3_ref2v_turbo_fusion_8step_v1.0_pruned_comfyui.safetensors",
        "8208de8caabf9f26d3b29f5897afc747a8c817ddf2c1ac43dab865d3c8ca5fb7", 5.22,
        sigma_shift=(12.0, 3.0), layout=FORMAT_COMFY, pruned=True,
    ),
    # Pika H3 Flex: one rank-128 adapter per partition, sampled on the schedule of its own pipeline.
    "sampler_adapter-pika-flex-fl2va": sampler_adapter(
        "pika-flex-6step", WORKFLOW_FL2VA, len(PIKA_DENOISING_STEP_LIST) - 1, PIKA_REPO, PIKA_REVISION, "fl2va/adapter.safetensors",
        "8ed6115d647ab11c1b38d04e63c4c6e1594128ae312f7b5635cd50563b7b9327", 2.8,
    ),
    "sampler_adapter-pika-flex-ref2va": sampler_adapter(
        "pika-flex-6step", WORKFLOW_REF2VA, len(PIKA_DENOISING_STEP_LIST) - 1, PIKA_REPO, PIKA_REVISION, "ref2va/adapter.safetensors",
        "eef684ba1258f0cdbbbda6128188ad2688417f2eb17ff875375e74a32b6d61b5", 2.8,
    ),
    # Decodes in float32 beside an official transformer and in bf16 beside a pruned one (the ``bf16`` precision).
    "vae": {
        "kind": "vae", "format": FORMAT_DIFFUSERS, "size_gb": 10.4, "license": BASE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 9933, **VAE_ACTIVATION},
        "precisions": {"bf16": {"memory_plans": WHOLE_PLANS, "memory": {"mib": 5312, **VAE_BF16_ACTIVATION}}},
        "sources": (source(BASE_REPO, BASE_REVISION, "vae", VAE_FILES),),
    },
    "audio_vae": {
        "kind": "audio_vae", "format": FORMAT_DIFFUSERS, "size_gb": 0.6, "license": BASE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 578, **AUDIO_VAE_ACTIVATION},
        "sources": (source(BASE_REPO, BASE_REVISION, "audio_vae", AUDIO_VAE_FILES),),
    },
    "tokenizer": {
        "kind": "tokenizer", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "tokenizer", TOKENIZER_FILES),),
    },
    "processor": {
        "kind": "processor", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "processor", PROCESSOR_FILES),),
    },
    "scheduler": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "audio_scheduler": {
        "kind": "audio_scheduler", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "audio_scheduler", SCHEDULER_FILES),),
    },
    "pipeline-index": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "", PIPELINE_INDEX_FILES),),
    },
    "pika-scheduler": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(PIKA_REPO, PIKA_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "pika-audio_scheduler": {
        "kind": "audio_scheduler", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(PIKA_REPO, PIKA_REVISION, "audio_scheduler", SCHEDULER_FILES),),
    },
    "pika-pipeline-index": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(PIKA_REPO, PIKA_REVISION, "", PIKA_PIPELINE_INDEX_FILES),),
    },
}

# Components every model uses beside its transformer and conditioner.
SHARED_COMPONENTS = ("vae", "audio_vae", "tokenizer", "processor", "text_encoder-config")
# The index and scheduler configs of each provider's pipeline.
BASE_PIPELINE_COMPONENTS = ("scheduler", "audio_scheduler", "pipeline-index")
PIKA_PIPELINE_COMPONENTS = ("pika-scheduler", "pika-audio_scheduler", "pika-pipeline-index")
# Component option rows in order of preference (``modoforge_runtime_protocol.components``).
# W6A8 leads the pruned transformers: the smallest file, the one a 24 GB card holds whole.
PRUNED_TRANSFORMER_PRECISIONS = ("w6a8", "int8", "fp8", "bf16")
# Sulphur-3 leads with its smallest file as well; SulphurAI publishes no other precision of the recommended network.
SULPHUR_TRANSFORMER_CHOICES = (
    ("w4a8", ("transformer-fl2va-sulphur3-w4a8",)), ("bf16", ("transformer-fl2va-sulphur3-bf16",)),
)
# An official network is the reference, so its conditioner defaults to the official shards as well.
TEXT_ENCODER_CHOICES = {
    False: (
        ("bf16", ("text_encoder-bf16",)), ("int8", ("text_encoder-comfy-int8",)),
        ("nvfp4", ("text_encoder-comfy-nvfp4",)),
    ),
    True: (
        ("int8", ("text_encoder-comfy-int8",)), ("bf16", ("text_encoder-bf16",)),
        ("nvfp4", ("text_encoder-comfy-nvfp4",)),
    ),
}
FL2VA_CAPABILITIES = (
    "text_to_video", "first_frame_to_video", "last_frame_to_video",
    "first_last_frame_to_video", "joint_audio_generation", "style_lora",
)
REF2VA_CAPABILITIES = (
    "reference_to_video", "image_reference", "video_reference", "audio_reference",
    "joint_audio_generation", "style_lora",
)
FL2VA_MODES = ("text_to_video", "image_to_video", "first_last_frame_to_video")
REF2VA_MODES = ("reference_to_video",)


def transformer_choices(workflow: str, pruned: bool) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Rows of the transformer slot of a MiniMaxAI partition; an official network exists in bf16 only."""
    if not pruned:
        return (("bf16", (f"transformer-{workflow}-bf16",)),)
    return tuple((precision, (f"transformer-{workflow}-comfy-{precision}",)) for precision in PRUNED_TRANSFORMER_PRECISIONS)


def sampler_choices(workflow: str, pruned: bool) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return (("euler", ()), *(
        (spec["preset"], (name,)) for name, spec in COMPONENTS.items()
        if spec["kind"] == "sampler_adapter" and spec["workflow"] == workflow
        and "sigma_shift" in spec and spec.get("pruned", pruned) == pruned
    ))


def unit_declarations(components: Mapping[str, str]) -> dict[str, Mapping[str, Any]]:
    """Ledger entry of each pipeline unit (the selected ``components`` by role), in pipeline order."""
    vae = COMPONENTS[components["vae"]]
    return {
        "text_encoder": COMPONENTS[components["text_encoder"]], "transformer": COMPONENTS[components["transformer"]],
        "vae": vae["precisions"]["bf16"] if COMPONENTS[components["transformer"]]["pruned"] else vae,
        "audio_vae": COMPONENTS[components["audio_vae"]],
    }


def request_activations(components: Mapping[str, str], *, pixels: int, num_frames: int) -> dict[str, int]:
    """Activation estimate, in bytes, of each pipeline unit for a ``pixels`` canvas of ``num_frames`` frames."""
    memory = {name: declaration["memory"] for name, declaration in unit_declarations(components).items()}
    transformer, vae, frame_pixels = memory["transformer"], memory["vae"], pixels * num_frames
    return {
        "text_encoder": memory["text_encoder"]["activation_mib"] * MIB,
        "transformer": transformer["activation_mib"] * MIB + transformer["activation_per_frame_pixel"] * frame_pixels,
        "vae": vae["activation_per_pixel"] * pixels + vae["activation_per_frame_pixel"] * frame_pixels,
        "audio_vae": memory["audio_vae"]["activation_mib"] * MIB,
    }


def declared_units(
    components: Mapping[str, str], *, pixels: int = REFERENCE_PIXELS, num_frames: int = REFERENCE_FRAMES,
) -> list[Unit]:
    """Units of one request as the manifest declares them, in pipeline order; the reference request by default."""
    activations = request_activations(components, pixels=pixels, num_frames=num_frames)
    return [
        declared_unit(name, UNIT_DEMANDS[name], declaration, activations[name])
        for name, declaration in unit_declarations(components).items()
    ]


def model_entry(
    *,
    model_id: str,
    workflow: str,
    pruned: bool,
    source: str,
    transformers: Sequence[tuple[str, tuple[str, ...]]],
    pipeline_components: tuple[str, ...],
    sampler_adapters: Sequence[tuple[Any, ...]],
    text_to_video: bool,
) -> dict[str, object]:
    capabilities = FL2VA_CAPABILITIES if workflow == WORKFLOW_FL2VA else REF2VA_CAPABILITIES
    modes = FL2VA_MODES if workflow == WORKFLOW_FL2VA else REF2VA_MODES
    spec: dict[str, object] = {
        "id": model_id,
        "status": "implemented",
        "workflow": workflow,
        "pruned": pruned,
        "components": (*SHARED_COMPONENTS, *pipeline_components),
        "component_options": {
            "transformer": {"parameters": ("model_precision",), "choices": tuple(transformers)},
            "text_encoder": {"parameters": ("text_encoder_precision",), "choices": TEXT_ENCODER_CHOICES[pruned]},
            "sampler_adapter": {"parameters": ("sampler_preset",), "choices": tuple(sampler_adapters)},
        },
        "adaln_curve": COMFY_ADALN_CURVE if pruned else None,
        "source": source,
        "license": BASE_LICENSE,
        "license_source": BASE_LICENSE_SOURCE,
        "commercial_use": True,
        "capabilities": tuple(item for item in capabilities if text_to_video or item != "text_to_video"),
        "supported_modes": tuple(item for item in modes if text_to_video or item != "text_to_video"),
        "video_fps": 24,
        "audio_sample_rate": 32000,
        "duration_seconds": (5, 15),
        "canvas_multiple": 32,
        "default_short_edge": 768,
    }
    components = component_roles(COMPONENTS, resolve_components(spec, {})[1])
    # For the default component options: MiB each plan level needs for the reference request (480p 16:9, 5 s), and the download.
    spec["memory_plans"] = PLAN_LEVELS
    spec["memory"] = plan_requirements(declared_units(components))
    spec["download_gb"] = round(sum(float(COMPONENTS[name].get("size_gb", 0)) for name in components.values()), 1)
    return spec


MINIMAX_MODELS = tuple(
    model_entry(
        model_id=f"minimax-h3-{workflow}{'-pruned' if pruned else ''}", workflow=workflow, pruned=pruned,
        source=BASE_SOURCE, transformers=transformer_choices(workflow, pruned),
        pipeline_components=BASE_PIPELINE_COMPONENTS, sampler_adapters=sampler_choices(workflow, pruned), text_to_video=True,
    )
    for workflow in WORKFLOWS for pruned in (False, True)
)
# Sulphur-3 runs like the pruned keyframe partition it was finetuned from: MiniMaxAI's pipeline, Turbo adapters included.
SULPHUR_MODEL = model_entry(
    model_id="sulphur-3-fl2va", workflow=WORKFLOW_FL2VA, pruned=True,
    source=SULPHUR_SOURCE, transformers=SULPHUR_TRANSFORMER_CHOICES,
    pipeline_components=BASE_PIPELINE_COMPONENTS, sampler_adapters=sampler_choices(WORKFLOW_FL2VA, True), text_to_video=True,
)
BASE_MODELS = (*MINIMAX_MODELS, SULPHUR_MODEL)
# Pika H3 Flex anchors the keyframe partition on a first or last frame: it has no text-only mode.
PIKA_MODELS = tuple(
    model_entry(
        model_id=f"pika-h3-flex-{workflow}{'-pruned' if pruned else ''}", workflow=workflow, pruned=pruned,
        source=BASE_SOURCE, transformers=transformer_choices(workflow, pruned),
        pipeline_components=PIKA_PIPELINE_COMPONENTS, sampler_adapters=(("pika-flex-6step", (f"sampler_adapter-pika-flex-{workflow}",)),), text_to_video=False,
    )
    for workflow in WORKFLOWS for pruned in (False, True)
)
SUPPORTED_MODELS = (*BASE_MODELS, *PIKA_MODELS)
SUPPORTED_MODEL_IDS = tuple(str(item["id"]) for item in SUPPORTED_MODELS)
MODELS_BY_ID = {str(item["id"]): item for item in SUPPORTED_MODELS}
DEFAULT_MODEL = "minimax-h3-fl2va-pruned"
PIKA_DEFAULT_MODEL = "pika-h3-flex-fl2va-pruned"
COMPONENT_OPTION_KEYS = option_keys(SUPPORTED_MODELS)

LORA_CATEGORIES = ("style", "character", "motion", "effect")
COMPOSABLE_STACK_LIMIT = 4

LORAS = (
    LoraRecord(
        id="fal-realism-people", display_name="Realism People (fal)",
        role="composable", category="style", workflows=WORKFLOWS,
        source=LoraSource(
            repo=FAL_REALISM_REPO, revision=FAL_REALISM_REVISION,
            filename="h3-realism-people-t2v-i2v-r2v.safetensors", size=131229656,
            sha256="acc529601d2da117fb81179e76c56e488a3beab1171659d305f04fa3655b787e",
        ),
        trigger_words=("r34l1sm",), default_scale=1.0, scale_range=(0.6, 1.0),
        license=BASE_LICENSE, tags=("realism", "people"), notes="0.6-0.8 for a lighter touch",
    ),
)

SERVER = {
    "protocol": "video-generation-v1",
    "supports_sessions": False,
    "supports_generation_cancellation": True,
    "default_concurrency": 1,
    "transport_scope": "local-filesystem",
}
FEATURES_COMMON = {
    "supports_audio_generation": True,
    "supports_negative_prompt": False,
    "supports_guidance_scale": False,
    "supports_seed": True,
    "supports_lora": True,
    "supports_callback": False,
    "supports_batch_submit": False,
    "supported_input_roles": ("first_frame", "last_frame", "reference_image", "reference_video", "reference_audio"),
    "max_reference_images": 9,
    "max_reference_videos": 3,
    "max_reference_audio": 3,
    "max_references": 12,
    "supported_durations_sec": (5, 15),
    "composable_lora_limit": COMPOSABLE_STACK_LIMIT,
}


def provider_entry(
    *, provider: str, default_model: str, models: tuple[dict[str, object], ...], sampler: dict[str, object],
    features: dict[str, object],
) -> dict[str, object]:
    """A provider over its own models, with the modes they cover and the components they are assembled from."""
    used = {
        name
        for model in models
        for names in (model["components"], *(row[-1] for slot in model["component_options"].values() for row in slot["choices"]))
        for name in names
    }
    return {
        "kind": KIND,
        "provider": provider,
        "default_model": default_model,
        "sampler": sampler,
        "features": {
            **FEATURES_COMMON, **features,
            "supported_modes": tuple(dict.fromkeys(mode for model in models for mode in model["supported_modes"])),
        },
        "server": SERVER,
        "supported_models": models,
        "supported_components": tuple({"id": name, **spec} for name, spec in COMPONENTS.items() if name in used),
    }


PROVIDERS = (
    provider_entry(
        provider=PROVIDER_BASE, default_model=DEFAULT_MODEL, models=BASE_MODELS,
        sampler={
            "kind": "euler", "default_steps": DEFAULT_INFERENCE_STEPS, "step_range": INFERENCE_STEP_RANGE,
            "presets": option_choices(BASE_MODELS, "sampler_preset"),
        },
        features={"supports_inference_steps": True},
    ),
    provider_entry(
        provider=PROVIDER_PIKA, default_model=PIKA_DEFAULT_MODEL, models=PIKA_MODELS,
        sampler={
            "kind": "pika_flex_six_step", "presets": option_choices(PIKA_MODELS, "sampler_preset"),
            "default_steps": len(PIKA_DENOISING_STEP_LIST) - 1, "denoising_step_list": PIKA_DENOISING_STEP_LIST,
            "canvas_tiers": ("480p", "768p"),
        },
        features={"supports_inference_steps": False},
    ),
)


def component_catalog(root: Path) -> ComponentCatalog:
    """The declared components and models with their files under one models root."""
    return ComponentCatalog(root=root, components=COMPONENTS, models=MODELS_BY_ID)


def loras_dir(root: Path) -> Path:
    return root / LORAS_DIRNAME


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    rule = component_catalog(root).scan_rule()
    return {(KIND, provider): rule for provider in PROVIDER_NAMES}


__all__ = [
    "BASE_LICENSE", "BASE_MODELS", "BASE_PIPELINE_COMPONENTS", "BASE_REPO", "BASE_REVISION",
    "COMFY_ADALN_CURVE", "COMFY_REPO", "COMFY_REVISION", "COMPONENTS", "COMPONENT_OPTION_KEYS",
    "COMPOSABLE_STACK_LIMIT", "DEFAULT_INFERENCE_STEPS", "DEFAULT_MODEL",
    "FAL_REALISM_REPO", "FAL_REALISM_REVISION", "FORMAT_COMFY", "FORMAT_DIFFUSERS", "FORMAT_PEFT",
    "INFERENCE_STEP_RANGE", "KIND", "LORAS", "LORA_CATEGORIES", "MINIMAX_MODELS", "MODELS_BY_ID",
    "PIKA_DEFAULT_MODEL", "PIKA_DENOISING_STEP_LIST", "PIKA_MODELS", "PIKA_PIPELINE_COMPONENTS", "PIKA_REPO",
    "PIKA_REVISION", "PROVIDERS", "PROVIDER_BASE", "PROVIDER_NAMES", "PROVIDER_PIKA",
    "PRUNED_TRANSFORMER_PRECISIONS", "QUANT_FP8", "QUANT_INT8", "QUANT_NVFP4_AWQ", "QUANT_W4A8", "QUANT_W6A8",
    "REFERENCE_FRAMES", "REFERENCE_PIXELS", "SHARED_COMPONENTS", "SULPHUR_MODEL", "SULPHUR_REPO", "SULPHUR_REVISION",
    "SULPHUR_TRANSFORMER_CHOICES", "SUPPORTED_MODELS", "SUPPORTED_MODEL_IDS",
    "TEXT_ENCODER_CHOICES", "TURBO_REPO", "TURBO_REVISION", "UNIT_DEMANDS", "WHOLE_PLANS",
    "WORKFLOWS", "WORKFLOW_FL2VA", "WORKFLOW_REF2VA", "component_catalog", "declared_units", "loras_dir",
    "model_scan_rules", "request_activations", "shard_files", "source", "unit_declarations",
]
