# video-generation-minimax-h3 runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone runtime for MiniMax-H3 joint video + stereo-audio generation through the
diffusers modular pipelines. One runtime, two providers, one per pipeline, over one shared
component store:

| provider | pipeline |
|---|---|
| `minimax-h3` | Euler. The preset selects the weights, sigma shifts and default step count. Each request can set `--num-inference-steps` to 1–100 model evaluations. |
| `minimax-h3-pika-flex` | Native Pika Flex stochastic schedule. Omit the step count or set it to 6. Uses 480p/768p canvas buckets. FL2VA requires a first or last frame. |

### Sampler presets

Select one `--sampler-preset` at load time. The number in a preset name is its default evaluation count.

| `--sampler-preset` | Partition | Default steps |
|---|---|---:|
| `euler` | FL2VA / Ref2VA | 50 |
| `lightx2v-turbo-4step`, `lightx2v-turbo-8step` | FL2VA / Ref2VA | 4 / 8 |
| `pika-turbo-2step-draft` | Ref2VA | 2 |
| `pika-turbo-4step-full`, `pika-turbo-4step-lite` | FL2VA / Ref2VA | 4 |
| `pika-turbo-8step-hd` | FL2VA / Ref2VA | 8 |
| `lightx2v-fusion-4step-full`, `lightx2v-fusion-4step-lite` | Ref2VA | 4 |
| `lightx2v-fusion-8step-full`, `lightx2v-fusion-8step-lite` | Ref2VA | 8 |
| `pika-flex-6step` | FL2VA / Ref2VA (native Pika) | 6 |

Fusion selects native weights for the official Ref2VA model and curve-projected weights for the pruned model. Sulphur-3 takes the FL2VA Euler presets. [Pika Turbo](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/tree/dcacd93a50f714ba1cd61c7ca2cc5f65e9a1ec60) · [LightX2V Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/tree/660ce29d8082a504bc14bf6b7299e60441c05633)

## Models and weights

`--model` names the network: a transformer partition (`fl2va` for text and keyframes, `ref2va`
for references), official or pruned, or Sulphur-3, a community finetune of the pruned `fl2va`
partition. Each provider has its own models and takes its default when `--model` is omitted.
The weight files that run a model are components, chosen by the component options; each may be
left out:

| provider | model | network | `--model-precision` | `--text-encoder-precision` | `--sampler-preset` |
|---|---|---|---|---|---|
| `minimax-h3` | `minimax-h3-{fl2va,ref2va}` | MiniMaxAI's official transformer | `bf16` | `bf16` when omitted; `int8`, `nvfp4` | `euler` by default |
| `minimax-h3` | `minimax-h3-{fl2va,ref2va}-pruned` (`fl2va` is the default) | Comfy-Org's pruned transformer in AdaLN curve form | `w6a8` when omitted; `int8`, `fp8`, `bf16` | `int8` when omitted; `bf16`, `nvfp4` | as above |
| `minimax-h3` | `sulphur-3-fl2va` | SulphurAI's Sulphur-3, a finetune of the pruned `fl2va` transformer | `w4a8` when omitted; `bf16` | `int8` when omitted; `bf16`, `nvfp4` | `euler` by default |
| `minimax-h3-pika-flex` | `pika-h3-flex-{fl2va,ref2va}` | the official transformer with Pika's adapter | `bf16` | `bf16` when omitted; `int8`, `nvfp4` | `pika-flex-6step` |
| `minimax-h3-pika-flex` | `pika-h3-flex-{fl2va,ref2va}-pruned` (`fl2va` is the default) | the pruned transformer with Pika's adapter | `w6a8` when omitted; `int8`, `fp8`, `bf16` | `int8` when omitted; `bf16`, `nvfp4` | `pika-flex-6step` |

An omitted option takes the model's first choice, and each model lists its own: an official
network is the reference, so its conditioner defaults to the official bf16 shards as well. The
manifest states this per model: `component_options` maps the option values to component ids,
`components` lists what every choice uses (VAEs, tokenizer, processor, the conditioner's config
and the pipeline's index and schedulers), and `supported_components` holds each component's
files, size, license, quantization and memory. `models list` reports each component's
`downloaded` state, and a model as downloaded once one choice of every option is complete.

| component | source |
|---|---|
| transformer, official `bf16` | `MiniMaxAI/MiniMax-H3@42ed227e` diffusers shards (66.3 GB per partition) |
| transformer, pruned | `Comfy-Org/MiniMax-H3@54472221` single files per partition: `bf16` (40.2 GB), `int8_convrot` (21.0 GB), `fp8_scaled` (21.0 GB), `w6a8` (16.0 GB) |
| transformer, Sulphur-3 | `SulphurAI/Sulphur-3@988224b9` single files, pinned by sha256: `s3.safetensors` (`bf16`, 40.2 GB), `quantized/s3_w4a8.safetensors` (`w4a8`, 11.4 GB) |
| conditioner (Qwen3-VL-32B, read at layer 50) | official `bf16` shards (66.7 GB); Comfy-Org `int8_convrot` (27.1 GB) and `nvfp4_awq` (15.7 GB) |
| sampler adapter | Each component declares its upstream repository, revision, file, download size and SHA-256 in the manifest. |

The transformer, conditioner and sampler options are independent of each other. What the usual
pairings need, on either partition:

| model | `--model-precision` | `--text-encoder-precision` | for | download | free VRAM (GiB): `resident` / `staged` / `streamed` |
|---|---|---|---|---|---|
| `minimax-h3-fl2va` | `bf16` | `bf16` | reference quality, datacenter GPUs | 144.0 GB | 124.9 / 66.7 / 14.2 (≈20 min for a 5 s 544×960 Turbo clip streamed on a 3090 Ti) |
| `minimax-h3-fl2va-pruned` | `bf16` | `bf16` | the pruned reference, workstation GPUs | 117.9 GB | 96.2 / 49.7 / 8.5 |
| `minimax-h3-fl2va-pruned` | `int8` | `int8` | consumer GPUs, quality | 59.1 GB | 55.5 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `fp8` | `int8` | Ada/Hopper/Blackwell GPUs (native FP8 kernels from sm89 on) | 59.1 GB | 55.5 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `w6a8` | `int8` | consumer GPUs, the default | 54.1 GB | 50.9 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `w6a8` | `nvfp4` | consumer GPUs, the smallest download | 42.7 GB | 41.0 / 19.9 / 8.5 |
| `sulphur-3-fl2va` | `w4a8` | `int8` | Sulphur-3 on consumer GPUs, its default | 49.5 GB | 46.7 / 27.0 / 8.5 |
| `sulphur-3-fl2va` | `w4a8` | `nvfp4` | Sulphur-3 with every component whole on a 24 GB card | 38.1 GB | 36.7 / 17.1 / 8.5 |
| `sulphur-3-fl2va` | `bf16` | `int8` | Sulphur-3 unquantized, workstation GPUs | 78.3 GB | 73.5 / 42.4 / 8.5 |

The VRAM column is what the reference request (480p 16:9, 5 s) needs free under each
`--memory-plan` level, derived from the per-component declarations. A model's `memory` table in
the manifest states it for the default options; any other combination is admitted against the
same declarations and the resident size of the loaded adapters when the engine starts. Denoising and decoding activations grow with
canvas × frames: streamed, the default model needs 9.3 GiB for a 5 s 544×960 clip and 12.5 GiB
at the default 768p canvas, where a 10 s clip needs 19.4 GiB and the longest one (345 frames,
14.4 s; what `--duration 15` generates) 26.3 GiB. `streamed` additionally wants the
transformer's blocks in host RAM (64 GiB for the official `bf16`, 40 for the pruned `bf16`, 22
for INT8/FP8, 18 for W6A8, 14 for Sulphur-3's W4A8); with less they are read from disk every step.

The official transformers pull straight from `MiniMaxAI/MiniMax-H3@42ed227e`. The pruned ones
are Comfy-Org's redistribution (`Comfy-Org/MiniMax-H3@54472221`): single safetensors files in
ComfyUI's module layout, quantized in comfy-kitchen's formats. The runtime maps them onto the
diffusers transformer (fused QKV split, SwiGLU halves reordered, AdaLN curve table +
pre-composed projections) and the transformers Qwen3-VL conditioner at load time;
`comfy-kitchen` supplies the kernels, whose prebuilt CUDA backend needs a cu130 torch (the
installer default). INT8, W6A8 and W4A8 kernels are native from Ampere (sm80) on; FP8 needs sm89+ and
otherwise dequantizes inside every matmul (memory savings only). The NVFP4 conditioner is
flagged weight-only by Comfy-Org and dequantizes on every GPU, so it trades encode speed for
11 GB less download and per-encode streaming. `doctor` prints which formats run natively on the
current GPU. Beside an official transformer the video VAE decodes in float32, beside a pruned
one in bf16.

`sulphur-3-fl2va` is Sulphur-3 (`SulphurAI/Sulphur-3@988224b9`), a community finetune of the
keyframe partition released under the same MiniMax H3 Community License and published in the
pruned single-file layout: `s3.safetensors`, the file its authors recommend (their RL adapter
merged in), and its W4A8 quantization, which names the quantized modules in the safetensors
header. It loads and samples like `minimax-h3-fl2va-pruned` and takes the same conditioners,
Turbo adapters and LoRAs. Its authors publish it as uncensored: it does not carry the content
tuning of MiniMaxAI's weights and the runtime adds no filter, so what it may be asked for is the
caller's policy. The repository's other files (`s3_raw*` without the RL adapter, the untrained
`s3_ref2va`, the corrector network and `experimental/`) are not components.

Every conditioner — the official bf16 shards and Comfy-Org's quantized files alike — goes
through the same block loader, which reads only decoder layers 0-49, the embeddings and the
vision tower: MiniMax-H3 conditions on `hidden_states[50]`, so the official checkpoint's
layers 50-63, `lm_head` and final norm are never touched. The bf16 conditioner therefore has
one source (`text_encoder-bf16`) and costs the same device memory and per-encode read volume as
a pre-cut file would; Comfy-Org's bf16 conditioner is not a component.

```bash
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned                   # the default options
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned --sampler-preset lightx2v-turbo-4step   # adds the 4-step Turbo adapter only
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-ref2va --text-encoder-precision int8
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-ref2va-pruned --model-precision int8 --sampler-preset lightx2v-fusion-4step-lite
bin/models-pull --kind video-generation --provider minimax-h3 --model sulphur-3-fl2va                           # Sulphur-3's W4A8 transformer beside the shared components
bin/models-pull --kind video-generation --provider minimax-h3-pika-flex --model pika-h3-flex-fl2va-pruned       # adds Pika's adapter and pipeline configs
bin/models-pull --kind video-generation --provider minimax-h3 --component transformer-fl2va-comfy-int8          # one component by id
```

`--model` pulls the components its options select and skips the ones already complete, so a
second precision, a Turbo adapter or the Pika model of a network only downloads its own files.
`models prefetch` pulls each provider's default model with its default options, which include
no Turbo adapter.

Pruning is the ComfyUI "pruned" recipe: the 2688-dim `silu(time_embedder(t))` curve is
sampled on a grid, kept at low rank, and every AdaLN projection is pre-composed with the
basis. Attention and MLP weights are untouched, so LoRAs targeting them run unchanged on
pruned models. Full-width AdaLN adapters need either an official model or a curve-projected export such as pruned Fusion.

### Turbo adapter versions and reported issues

The sigma shifts come from lightx2v's release posts in the
[repository discussions](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions); the
reports below are from the same threads. None of them has been reproduced or ruled out on this
runtime.

| adapter | upstream setting | reported |
|---|---|---|
| `fl2va` 4-step v1.3 | video shift 6 ([#57](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/57)) | A ComfyUI user got unusable output once it ran beside other LoRAs (fal Realism People, Motion Repair) or sparse attention, while v1.2 was fine in the same workflow. Raising its strength to 2.0, as the lightx2v team suggested, helped only without other LoRAs; the team noted the issue for a later release. Check a clip when stacking `--lora` on `--sampler-preset lightx2v-turbo-4step` |
| `fl2va` 8-step v1.1 | video shift 6 (#57) | lightx2v's own comparison lists cases it struggles with next to v1.2 |
| `fl2va` 8-step v1.2 | video shift 12, audio 3 ([#62](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/62)) | It also adapts the AdaLN projections, and lightx2v confirms it needs the unpruned base, so only `minimax-h3-fl2va` selects it. Users asked for a pruned-compatible release; a third-party re-ranked conversion exists and is not used here |
| `ref2va` 4-step v1.0, 8-step v1.1 | no number given: #57 states that shift 6 "applies to FL2V, not REF2V", so they keep the pipeline's 12 / 3 | One user of modified reference networks reported blurry, jittery output from the 4-step adapter and incoherent speech from the 8-step one, and preferred 8-step v1.0 |

## Memory plans

`--memory-plan` bounds how a model's components share the device. Loading only binds each
component to its weight files; a component reaches the device when the pipeline first runs
it, and idle ones give room back (last blocks first) when a later phase needs it. The levels
name what a placement amounts to: `resident` (everything stays loaded), `staged` (every
component takes the device whole, phase by phase) and `streamed` (a block stack, the
conditioner's layers or the transformer's blocks, runs with part of its blocks streamed from
the checkpoint). `auto` degrades as far as the device needs and reports the level it reached;
a named level forbids anything slower.

The manifest declares for every weight component the levels it can run at and what it occupies
once loaded (`memory_plans`, `memory`: trunk, block count, largest block and all blocks of a
stack, or the whole size of a component that never streams; the video VAE declares its bf16
precision separately). A plan the device cannot hold fails with `memory_plan_unfit` before
anything is loaded: at startup for the reference request, and at the start of every request for
its own canvas and length (denoising and decoding activations are estimated from the canvas and
canvas × frames; a request without a canvas counts the largest default one). Host RAM too small
for a streamed transformer's blocks does not fail the request; it is reported in the result's
`warnings`. Estimates can fall short: a request that runs out of device memory is run again
from its start, up to twice, with the component that ran out admitted on more. The shortfall is
logged and up to 1 GiB of it kept for later requests; the request fails with `out_of_memory`
only when the device cannot hold it then either.

The device budget is the VRAM free at startup, probed again per request; on WDDM drivers
(Windows, WSL2), which page VRAM to host RAM instead of failing, the allocator is capped at
it. The host budget is available RAM (cgroup limits included): the blocks a streamed
transformer re-reads every step stay in host RAM as far as it reaches, everything else is
read from the checkpoint when needed. The server loads the transformer before it reports
ready and lists the planned placement in its load options; `doctor` prints both budgets and
what each level of the default model needs beside them.

`--shared-gpu-memory <size>` (`8G`, `8GB`, `512M`, `512MB`; load option `shared_gpu_memory`
in the server) states how much host RAM a WDDM driver may lend the run as shared GPU memory;
other platforms refuse it. A request the device budget cannot hold is then admitted against
the budget plus this amount instead of failing with `memory_plan_unfit`, and the allocator cap
rises with it (torch cannot cap above the card's own memory; past that only the driver bounds
the process). The driver puts whatever is allocated once the card is full into host RAM and
never moves it back, however idle the older allocations are, so this buys admission, not
speed: components still take turns and stream against the device budget, what overflows runs
an order of magnitude slower, and the result's `warnings` say when a component needs more
than the device budget or reserved more than it was admitted on. The lent memory is the
Windows host's RAM, which the host budget measured inside WSL does not see: leave room for it.

`scripts/validate_memory_manifest.py` (run with the runtime's Python) compares the declared
sizes with the downloaded weight files, header by header; `--print` emits them in the form
the manifest declares, `--activations` runs the reference request and one twice as long with
the 4-step Turbo adapter and compares each phase's measured growth with its estimate. Loading
itself refuses weights that depart from their declaration.

## LoRAs

LoRAs are managed assets addressed by id, never by path:

```bash
bin/loras list
bin/loras pull --id fal-realism-people
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow fl2va --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow fl2va --workflow ref2va
bin/loras inspect --id brand
```

Records live in the builtin catalogue (`manifest.LORAS`), the user registry
(`<models_root>/loras/registry.json`) and the `lora.json` marker written next to every
downloaded file. Composable LoRAs (style, character, motion, effect) stack up to four per
request as `--lora id[:scale]`. Sampler adapters are model components selected by `--sampler-preset`.

## Generate

The inference runtime requires Python 3.12 and installs `transformers==5.26.0`, `huggingface-hub==2.5.0`, and `diffusers==0.43.0`.

```bash
bin/generate --model minimax-h3-fl2va-pruned \
  --sampler-preset lightx2v-turbo-4step --prompt "A red fox trotting through a snowy pine forest" \
  --image /abs/first.png --duration 6 --height 544 --width 960 \
  --lora fal-realism-people:0.8 --output /abs/out.mp4

bin/generate --model minimax-h3-ref2va-pruned --model-precision int8 \
  --sampler-preset lightx2v-fusion-4step-lite --num-inference-steps 7 \
  --prompt "..." --reference image:/abs/subject.png --reference audio:/abs/voice.wav \
  --output /abs/out.mp4

bin/generate --model sulphur-3-fl2va --sampler-preset lightx2v-turbo-8step \
  --prompt "..." --image /abs/first.png --last-image /abs/last.png --output /abs/out.mp4

bin/generate --provider minimax-h3-pika-flex \
  --prompt "..." --image /abs/first.png --height 480 --width 832 --output /abs/out.mp4
```

`--memory-plan` and `--attention-backend` are hardware policies (startup-only in the server);
the model and its component options decide the weights. The result JSON names what ran: the
model, the completed option values and the component behind each role.

## Server

```bash
bin/server run --provider minimax-h3 --model minimax-h3-fl2va-pruned --sampler-preset lightx2v-turbo-4step \
  --lora fal-realism-people --state-file /tmp/h3.json --parent-pid $$ --transport tcp
```

Protocol `video-generation-v1`: `POST /v1/video/generations`, `GET`/`DELETE`
`/v1/video/generations/{id}`. The component options, `--sampler-preset` among them, are load
options: a server samples every request with the adapter it started with. Composable LoRAs are
preloaded at startup; requests may re-weight them but cannot add new ids. Concurrency is 1.

Set `extra_body.modoforge.num_inference_steps` to override an Euler preset for one request. A server can generate a four-step clip and a seven-step clip with the same loaded weights. The CLI result JSON records the selected `sampler_preset` and effective `num_inference_steps`.
