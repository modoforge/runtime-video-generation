"""CLI parameter and command declarations for the MiniMax-H3 runtime."""

from __future__ import annotations

from modoforge_runtime_common.memory_env import SHARED_GPU_MEMORY_PARAM
from modoforge_runtime_common.memory_plan import MEMORY_PLANS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_runtime_protocol.components import option_choices

from modoforge_video_generation_minimax_h3_runtime.manifest import (
    DEFAULT_MODEL,
    KIND,
    PROVIDER_BASE,
    PROVIDER_NAMES,
    PROVIDER_PIKA,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS,
)

ATTENTION_BACKENDS = ("sdpa", "sage")

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example=PROVIDER_BASE,
        default=PROVIDER_BASE,
        choices=PROVIDER_NAMES,
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description=(
            "model identifier: a transformer partition (fl2va or ref2va), official or pruned, or the Sulphur-3 "
            "finetune of fl2va; each provider has its own models and takes its default model when omitted"
        ),
        example=DEFAULT_MODEL,
        choices=SUPPORTED_MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    # Component options: an omitted one takes the model's first choice.
    "model-precision": ParamSpec(
        key="model-precision",
        description="weight precision of the transformer; an official network exists in bf16 only",
        example="int8",
        choices=option_choices(SUPPORTED_MODELS, "model_precision"),
        request_sources=("load_options.model_precision",),
    ),
    "text-encoder-precision": ParamSpec(
        key="text-encoder-precision",
        description="weight precision of the Qwen3-VL-32B conditioner",
        example="nvfp4",
        choices=option_choices(SUPPORTED_MODELS, "text_encoder_precision"),
        request_sources=("load_options.text_encoder_precision",),
    ),
    "turbo-steps": ParamSpec(
        key="turbo-steps",
        description=(
            "sample a minimax-h3 model with the lightx2v Turbo adapter of this many model evaluations; "
            "when omitted the model samples without an adapter"
        ),
        example=4,
        type=int,
        choices=option_choices(SUPPORTED_MODELS, "turbo_steps"),
        request_sources=("load_options.turbo_steps",),
    ),
    "device": ParamSpec(
        key="device",
        description="CUDA execution device, such as cuda or cuda:0",
        example="cuda:0",
        default="cuda",
        request_sources=("load_options.device", "top.device"),
        provider_arg="device",
    ),
    "memory-plan": ParamSpec(
        key="memory-plan",
        description=(
            "device residency: components load on first use and share the device by phase; auto degrades "
            "as far as the device needs (idle components give room, then the transformer streams its last "
            "blocks), resident requires everything to stay loaded, staged allows components to take turns, "
            "streamed also allows transformer streaming; a named plan fails when the device needs a slower one"
        ),
        example="staged",
        default="auto",
        choices=MEMORY_PLANS,
        request_sources=("load_options.memory_plan",),
        provider_arg="memory_plan",
    ),
    "shared-gpu-memory": SHARED_GPU_MEMORY_PARAM,
    "attention-backend": ParamSpec(
        key="attention-backend",
        description="attention kernel backend",
        example="sage",
        default="sdpa",
        choices=ATTENTION_BACKENDS,
        request_sources=("load_options.attention_backend",),
        provider_arg="attention_backend",
    ),
    "lora": ParamSpec(
        key="lora",
        description="composable LoRA as id or id:scale; repeatable, applied in order",
        example="fal-realism-people:0.8",
        action="append",
        request_sources=("modoforge.loras", "top.loras"),
        provider_arg="loras",
    ),
    "prompt": ParamSpec(
        key="prompt",
        description="generation prompt",
        example="A red fox trotting through a snowy pine forest",
        request_sources=("top.prompt",),
        provider_arg="prompt",
    ),
    "image": ParamSpec(
        key="image",
        description="first keyframe image path (fl2va models)",
        example="/abs/first.png",
        path_like_file=True,
        request_sources=("top.image",),
        provider_arg="image",
    ),
    "last-image": ParamSpec(
        key="last-image",
        description="last keyframe image path (fl2va models)",
        example="/abs/last.png",
        path_like_file=True,
        request_sources=("top.last_image",),
        provider_arg="last_image",
    ),
    "reference": ParamSpec(
        key="reference",
        description=(
            "ordered reference as kind:path with kind image, video or audio (ref2va models); "
            "repeatable"
        ),
        example="image:/abs/subject.png",
        action="append",
        request_sources=("top.references",),
        provider_arg="references",
    ),
    "height": ParamSpec(
        key="height",
        description="canvas height in pixels, a multiple of 32",
        example=768,
        type=int,
        request_sources=("top.height", "modoforge.height"),
        provider_arg="height",
    ),
    "width": ParamSpec(
        key="width",
        description="canvas width in pixels, a multiple of 32",
        example=1344,
        type=int,
        request_sources=("top.width", "modoforge.width"),
        provider_arg="width",
    ),
    "duration": ParamSpec(
        key="duration",
        description="target duration in seconds between 5 and 15; snapped to the 24 fps frame grid, 345 frames (14.375 s) at most",
        example=5.0,
        type=float,
        request_sources=("top.duration", "modoforge.duration"),
        provider_arg="duration",
    ),
    "num-frames": ParamSpec(
        key="num-frames",
        description="explicit frame count at 24 fps, snapped up to 17n+5, 345 at most; overrides duration",
        example=124,
        type=int,
        request_sources=("modoforge.num_frames",),
        provider_arg="num_frames",
    ),
    "num-inference-steps": ParamSpec(
        key="num-inference-steps",
        description=(
            "model evaluations of a minimax-h3 model sampled without a Turbo adapter; "
            "a Turbo adapter and Pika H3 Flex fix their own"
        ),
        example=50,
        type=int,
        request_sources=("modoforge.num_inference_steps",),
        provider_arg="num_inference_steps",
    ),
    "seed": ParamSpec(
        key="seed",
        description="random seed; omit for a random draw",
        example=42,
        type=int,
        request_sources=("top.seed", "modoforge.seed"),
        provider_arg="seed",
    ),
    "output": ParamSpec(
        key="output",
        description="absolute output MP4 path (H.264 video + AAC stereo audio)",
        example="/abs/output.mp4",
        request_sources=("top.output",),
        provider_arg="output",
    ),
    "result-json": ParamSpec(
        key="result-json",
        description="optional path where result JSON will be written",
        example="/abs/result.json",
        request_sources=("top.result_json",),
    ),
}

COMPONENT_OPTION_PARAMETERS = (
    CommandParameter("model-precision"), CommandParameter("text-encoder-precision"), CommandParameter("turbo-steps"),
)
PROVIDER_IDENTITIES = ((KIND, PROVIDER_BASE), (KIND, PROVIDER_PIKA))

COMMANDS = {
    "generate": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("attention-backend"),
            CommandParameter("lora"),
            CommandParameter("prompt", True), CommandParameter("image"),
            CommandParameter("last-image"), CommandParameter("reference"),
            CommandParameter("height"), CommandParameter("width"),
            CommandParameter("duration"), CommandParameter("num-frames"),
            CommandParameter("num-inference-steps"), CommandParameter("seed"),
            CommandParameter("output", True), CommandParameter("result-json"),
        ),
        providers=PROVIDER_IDENTITIES,
    ),
    "server": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("attention-backend"),
            CommandParameter("lora"),
        ),
        providers=PROVIDER_IDENTITIES,
    ),
    "models-pull": CommandSpec(parameters=COMPONENT_OPTION_PARAMETERS, providers=PROVIDER_IDENTITIES),
}


__all__ = ["ATTENTION_BACKENDS", "COMMANDS", "MEMORY_PLANS", "PARAMS"]
