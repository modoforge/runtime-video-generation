# video-generation-minimax-h3 runtime

[English](README.md)

## 概述

基于 diffusers modular pipeline 的 MiniMax-H3 视频 + 立体声音频联合生成独立 runtime。一个
runtime、两个 provider（每条管线一个）共享同一组件存储：

| provider | 管线 |
|---|---|
| `minimax-h3` | Euler。预设决定加载的权重、sigma shift 和默认步数。每个请求均可用 `--num-inference-steps` 指定 1–100 次模型求值。 |
| `minimax-h3-pika-flex` | 原生 Pika Flex 六步随机采样。步数可省略或显式设为 6。画布使用 480p/768p bucket，FL2VA 需要首帧或尾帧。 |

### 采样预设

每个模型在加载时选择一个 `--sampler-preset`。预设名中的步数是省略请求步数时采用的值。

| `--sampler-preset` | 分区 | 默认步数 |
|---|---|---:|
| `euler` | FL2VA / Ref2VA | 50 |
| `lightx2v-turbo-4step`, `lightx2v-turbo-8step` | FL2VA / Ref2VA | 4 / 8 |
| `pika-turbo-2step-draft` | Ref2VA | 2 |
| `pika-turbo-4step-full`, `pika-turbo-4step-lite` | FL2VA / Ref2VA | 4 |
| `pika-turbo-8step-hd` | FL2VA / Ref2VA | 8 |
| `lightx2v-fusion-4step-full`, `lightx2v-fusion-4step-lite` | Ref2VA | 4 |
| `lightx2v-fusion-8step-full`, `lightx2v-fusion-8step-lite` | Ref2VA | 8 |
| `pika-flex-6step` | FL2VA / Ref2VA (原生 Pika) | 6 |

Fusion 自动为官方 Ref2VA 选择原生权重，为剪枝 Ref2VA 选择匹配 AdaLN 曲线的权重。Sulphur-3 使用 FL2VA 的 Euler 预设。 [Pika Turbo](https://huggingface.co/Pika-Labs/Pika-H3-Flex-Turbo-LoRA/tree/dcacd93a50f714ba1cd61c7ca2cc5f65e9a1ec60) · [LightX2V Fusion](https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion/tree/660ce29d8082a504bc14bf6b7299e60441c05633)

## 模型与权重

`--model` 指定网络：一个 transformer 分区（`fl2va` 用于文本和关键帧，`ref2va` 用于参考素材），官方版或剪枝版，
或者 Sulphur-3——社区对剪枝版 `fl2va` 分区的微调。
每个 provider 有自己的模型，省略 `--model` 时取该 provider 的默认模型。运行模型的权重文件是组件，由组件选项选择，
每个选项都可以省略：

| provider | model | 网络 | `--model-precision` | `--text-encoder-precision` | `--sampler-preset` |
|---|---|---|---|---|---|
| `minimax-h3` | `minimax-h3-{fl2va,ref2va}` | MiniMaxAI 官方 transformer | `bf16` | 省略时 `bf16`；`int8`、`nvfp4` | 默认 `euler` |
| `minimax-h3` | `minimax-h3-{fl2va,ref2va}-pruned`（`fl2va` 为默认） | Comfy-Org 的剪枝 transformer（AdaLN 曲线形式） | 省略时 `w6a8`；`int8`、`fp8`、`bf16` | 省略时 `int8`；`bf16`、`nvfp4` | 同上 |
| `minimax-h3` | `sulphur-3-fl2va` | SulphurAI 的 Sulphur-3，剪枝版 `fl2va` transformer 的微调 | 省略时 `w4a8`；`bf16` | 省略时 `int8`；`bf16`、`nvfp4` | 默认 `euler` |
| `minimax-h3-pika-flex` | `pika-h3-flex-{fl2va,ref2va}` | 官方 transformer + Pika adapter | `bf16` | 省略时 `bf16`；`int8`、`nvfp4` | `pika-flex-6step` |
| `minimax-h3-pika-flex` | `pika-h3-flex-{fl2va,ref2va}-pruned`（`fl2va` 为默认） | 剪枝 transformer + Pika adapter | 省略时 `w6a8`；`int8`、`fp8`、`bf16` | 省略时 `int8`；`bf16`、`nvfp4` | `pika-flex-6step` |

省略的选项取该模型的第一个选择，每个模型有自己的顺序：官方网络是参考实现，所以它的条件编码器默认也用官方 bf16 分片。
manifest 按模型给出这些信息：`component_options` 把选项值映射到组件 id，`components` 列出任何选择都要用的组件
（VAE、tokenizer、processor、条件编码器配置，以及管线的索引和 scheduler），`supported_components` 记录每个组件的
文件、大小、许可、量化方式和内存占用。`models list` 报告每个组件的 `downloaded` 状态；每个选项都有一个选择齐全时，
模型即为 downloaded。

| 组件 | 来源 |
|---|---|
| transformer，官方 `bf16` | `MiniMaxAI/MiniMax-H3@42ed227e` diffusers 分片（每个分区 66.3 GB） |
| transformer，剪枝 | `Comfy-Org/MiniMax-H3@54472221` 单文件，每个分区：`bf16`（40.2 GB）、`int8_convrot`（21.0 GB）、`fp8_scaled`（21.0 GB）、`w6a8`（16.0 GB） |
| transformer，Sulphur-3 | `SulphurAI/Sulphur-3@988224b9` 单文件，按 sha256 校验：`s3.safetensors`（`bf16`，40.2 GB）、`quantized/s3_w4a8.safetensors`（`w4a8`，11.4 GB） |
| 条件编码器（Qwen3-VL-32B，取第 50 层） | 官方 `bf16` 分片（66.7 GB）；Comfy-Org `int8_convrot`（27.1 GB）与 `nvfp4_awq`（15.7 GB） |
| sampler adapter | 每个组件在 manifest 中声明上游仓库、固定提交、文件、下载大小和 SHA-256。 |

transformer、条件编码器和采样预设三个选项互相独立。常用组合的需求（两个分区相同）：

| model | `--model-precision` | `--text-encoder-precision` | 适用 | 下载量 | 所需空闲显存（GiB）：`resident` / `staged` / `streamed` |
|---|---|---|---|---|---|
| `minimax-h3-fl2va` | `bf16` | `bf16` | 参考画质，数据中心 GPU | 144.0 GB | 124.9 / 66.7 / 14.2（3090 Ti 上 streamed 跑 5 秒 544×960 Turbo 片段约 20 分钟） |
| `minimax-h3-fl2va-pruned` | `bf16` | `bf16` | 剪枝版参考，工作站 GPU | 117.9 GB | 96.2 / 49.7 / 8.5 |
| `minimax-h3-fl2va-pruned` | `int8` | `int8` | 消费级 GPU，画质优先 | 59.1 GB | 55.5 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `fp8` | `int8` | Ada/Hopper/Blackwell GPU（sm89 起有原生 FP8 内核） | 59.1 GB | 55.5 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `w6a8` | `int8` | 消费级 GPU，默认 | 54.1 GB | 50.9 / 27.0 / 8.5 |
| `minimax-h3-fl2va-pruned` | `w6a8` | `nvfp4` | 消费级 GPU，下载量最小 | 42.7 GB | 41.0 / 19.9 / 8.5 |
| `sulphur-3-fl2va` | `w4a8` | `int8` | 消费级 GPU 上的 Sulphur-3，其默认选项 | 49.5 GB | 46.7 / 27.0 / 8.5 |
| `sulphur-3-fl2va` | `w4a8` | `nvfp4` | Sulphur-3，24 GB 显卡上每个组件都能整体驻留 | 38.1 GB | 36.7 / 17.1 / 8.5 |
| `sulphur-3-fl2va` | `bf16` | `int8` | 未量化的 Sulphur-3，工作站 GPU | 78.3 GB | 73.5 / 42.4 / 8.5 |

显存一列是参考请求（480p 16:9、5 秒）在每个 `--memory-plan` 级别下需要的空闲显存，由各组件的声明推导得出。manifest 中
模型的 `memory` 表给出默认选项下的数值；引擎启动时还会按实际加载的 adapter 大小计算显存需求。去噪与解码的激活显存随画幅 × 帧数增长：
默认模型在 streamed 下，5 秒 544×960 片段需 9.3 GiB，默认的 768p 画幅需 12.5 GiB；768p 下 10 秒片段需 19.4 GiB，
最长片段（345 帧、14.4 秒，即 `--duration 15` 实际生成的长度）需 26.3 GiB。`streamed` 还希望主存放得下 transformer 的块
（官方 `bf16` 64 GiB、剪枝 `bf16` 40 GiB、INT8/FP8 22 GiB、W6A8 18 GiB、Sulphur-3 的 W4A8 14 GiB），放不下时每步从磁盘读取。

官方 transformer 直接从 `MiniMaxAI/MiniMax-H3@42ed227e` 拉取。剪枝版来自 Comfy-Org 的再分发
（`Comfy-Org/MiniMax-H3@54472221`）：ComfyUI 模块布局的单文件 safetensors，量化格式为 comfy-kitchen 的
INT8 ConvRot / W6A8 / FP8 / NVFP4。runtime 在加载时把它们映射到 diffusers transformer（拆 fused QKV、交换 SwiGLU 两半、
AdaLN 曲线表 + 预合成投影）与 transformers Qwen3-VL 条件编码器；`comfy-kitchen` 提供
内核，其预编译 CUDA 后端需要 cu130 的 torch（安装器默认）。INT8、W6A8 与 W4A8 自 Ampere（sm80）起有原生内核；FP8 需要
sm89+，否则每次 matmul 内反量化（只省显存）。NVFP4 条件编码器被 Comfy-Org 标记为仅权重压缩，在任何 GPU 上都走反量化，
用编码速度换 11 GB 下载量与每次编码的流式读取。`doctor` 会打印当前 GPU 上哪些格式是原生的。视频 VAE 与官方
transformer 搭配时以 float32 解码，与剪枝 transformer 搭配时以 bf16 解码。

`sulphur-3-fl2va` 即 Sulphur-3（`SulphurAI/Sulphur-3@988224b9`）：社区对关键帧分区的微调，沿用 MiniMax H3 Community
License，以剪枝版的单文件布局发布——作者推荐的 `s3.safetensors`（已合入其 RL adapter）及其 W4A8 量化版，后者把量化模块
写在 safetensors 文件头里。它的加载和采样方式与 `minimax-h3-fl2va-pruned` 相同，可用同样的条件编码器、Turbo adapter 和
LoRA。作者将其作为无审查（uncensored）模型发布：它不带 MiniMaxAI 权重的内容调校，runtime 也不做任何过滤，允许用它生成
什么由调用方的策略决定。该仓库的其他文件（不含 RL adapter 的 `s3_raw*`、未训练的 `s3_ref2va`、corrector 网络与
`experimental/`）不作为组件。

所有条件编码器——官方 bf16 分片与 Comfy-Org 的量化文件一样——都经由同一个分块加载器，只读解码器第 0–49 层、词嵌入与视觉塔：
MiniMax-H3 取 `hidden_states[50]` 作为条件，官方权重里的第 50–63 层、`lm_head` 与末尾 norm 从不被读取。因此 bf16 条件编码器
只有一个来源（`text_encoder-bf16`），显存占用和每次编码的读盘量与一个预先裁切的文件完全相同；
Comfy-Org 的 bf16 条件编码器不作为组件。

```bash
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned                   # 默认选项
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-fl2va-pruned --sampler-preset lightx2v-turbo-4step   # 只补 4 步 Turbo adapter
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-ref2va --text-encoder-precision int8
bin/models-pull --kind video-generation --provider minimax-h3 --model minimax-h3-ref2va-pruned --model-precision int8 --sampler-preset lightx2v-fusion-4step-lite
bin/models-pull --kind video-generation --provider minimax-h3 --model sulphur-3-fl2va                           # 在共用组件之外只补 Sulphur-3 的 W4A8 transformer
bin/models-pull --kind video-generation --provider minimax-h3-pika-flex --model pika-h3-flex-fl2va-pruned       # 补 Pika adapter 和管线配置
bin/models-pull --kind video-generation --provider minimax-h3 --component transformer-fl2va-comfy-int8          # 按 id 拉取单个组件
```

`--model` 拉取其选项选中的组件，已齐全的跳过，所以换一种精度、加一个 Turbo adapter 或拉取同一网络的 Pika 模型时只下载
各自的文件。`models prefetch` 拉取每个 provider 的默认模型及其默认选项，其中不含 Turbo adapter。

剪枝即 ComfyUI "pruned" 方案：对 2688 维 `silu(time_embedder(t))` 曲线按网格采样、保留低秩基底，
并把每个 AdaLN 投影与基底预合成。attention 与 MLP 权重不变，因此命中它们的 LoRA 在剪枝模型上原样可用；
完整宽度的 AdaLN LoRA 需要官方模型；剪枝模型使用针对曲线投影的版本，如 Fusion 的 pruned 文件。

### Turbo adapter 的版本与已知反馈

sigma shift 取自 lightx2v 在[仓库讨论区](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions)的发布帖，下表的反馈来自同一批帖子。
这些反馈都还没有在本 runtime 上复现或排除。

| adapter | 上游给出的设置 | 反馈 |
|---|---|---|
| `fl2va` 4 步 v1.3 | 视频 shift 6（[#57](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/57)） | 有 ComfyUI 用户报告：与其他 LoRA（fal Realism People、Motion Repair）或稀疏注意力一起用时输出不可用，同一工作流换回 v1.2 即正常。lightx2v 团队建议把强度调到 2.0，只在不叠加其他 LoRA 时有改善；团队表示已记录，留待后续版本。`--sampler-preset lightx2v-turbo-4step` 叠加 `--lora` 时请先出一条片子确认 |
| `fl2va` 8 步 v1.1 | 视频 shift 6（#57） | lightx2v 自己的对比里列出了它相对 v1.2 表现较差的用例 |
| `fl2va` 8 步 v1.2 | 视频 shift 12、音频 3（[#62](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/62)） | 它还改动 AdaLN 投影，lightx2v 确认必须配未剪枝的基座，所以只有 `minimax-h3-fl2va` 选用它。有用户请求发布兼容剪枝基座的版本；存在第三方的降秩转换版，本 runtime 不使用 |
| `ref2va` 4 步 v1.0、8 步 v1.1 | 没有给出数值：#57 说 shift 6 的建议“适用于 FL2V，不适用于 REF2V”，因此沿用管线默认的 12 / 3 | 一位使用改装参考网络的用户报告：4 步 adapter 画面模糊抖动，8 步 adapter 语音不连贯，并认为 8 步 v1.0 更好 |

## 内存方案

`--memory-plan` 限定模型的各组件如何共用显存。加载只把各组件绑定到权重文件；组件在管线第一次用到它时才进入显存，
后续阶段需要空间时，空闲组件让出（先让末尾的块）。三个级别描述一次驻留的结果：`resident`（全部常驻）、
`staged`（每个组件在自己的阶段整体占用显存）、`streamed`（某个块栈——条件编码器的层或 transformer 的块——有一部分块
从检查点流式读取）。`auto` 按设备需要逐级退让，并如实报告达到的级别；显式指定某一级即禁止更慢的方式。

manifest 为每个权重组件声明它支持的级别和加载后的占用（`memory_plans`、`memory`：块栈记录主干、块数、最大单块
与全部块，不可流式的组件记录完整大小；视频 VAE 以 bf16 运行时的占用单独声明）。设备放不下所选模式时，在加载任何权重
之前以 `memory_plan_unfit` 报错：启动时按参考请求核算，之后每个请求开始时
按其画幅与时长再核算一次（去噪与解码的激活显存按画幅和画幅 × 帧数估算；未给画幅的请求按最大的默认画幅计）。
主存放不下流式 transformer 的块不会使请求失败，而是写入结果的 `warnings`。估算可能偏低：运行中显存耗尽的请求会从头
重跑，最多两次，耗尽显存的组件按更高的估算准入；缺口写入日志，其中至多 1 GiB 保留给之后的请求，仍放不下才以 `out_of_memory` 失败。

显存预算取启动时的空闲显存，每次请求重新探测；WDDM 驱动（Windows、WSL2）在显存不足时不报错而是换页到主存，
因此在这类环境下会把分配器上限设为该预算。主存预算取可用内存（计入 cgroup 限额）：流式 transformer 每步都要
重读的块在预算内留在主存，其余权重需要时再从检查点读取。server 在就绪前先加载 transformer，并在 load options
中列出规划的驻留结果；`doctor` 会打印这两个预算，以及默认模型各级别的需求与之对比的结果。

`--shared-gpu-memory <大小>`（`8G`、`8GB`、`512M`、`512MB`；server 中对应 load option `shared_gpu_memory`）
声明 WDDM 驱动可以借给本次运行的主存量（Windows 的“共享 GPU 内存”），其他环境传入会直接报错。设备预算放不下的
请求改按“预算 + 该值”准入，而不是以 `memory_plan_unfit` 拒绝；分配器上限同步抬高（torch 的上限不能超过显卡
自身显存，超过后只由驱动约束）。驱动把显存占满之后才分配的内容放进主存，之后不再迁回，无论先前的分配是否空闲，
所以这个参数换来的是“能跑”而不是速度：组件仍按设备预算轮换和流式，溢出的部分会慢一个数量级；某个组件需要的
显存超过设备预算、或实际占用超过准入额度时，会写入结果的 `warnings`。借出的内存来自 Windows 宿主机，WSL 内
测得的主存预算看不到这部分，需要自行留出余量。

`scripts/validate_memory_manifest.py`（用 runtime 自己的 Python 运行）逐个读取已下载权重的文件头，校验声明的占用
是否准确；`--print` 按 manifest 的声明形式输出实测值，`--activations` 用 4 步 Turbo adapter 跑参考请求和一个时长加倍的
请求，并把各阶段实测的显存增长与估算对比。加载时也会拒绝与声明不符的权重。

## LoRA

LoRA 是按 id 寻址的受管资产，不接受路径：

```bash
bin/loras list
bin/loras pull --id fal-realism-people
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow fl2va --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow fl2va --workflow ref2va
bin/loras inspect --id brand
```

记录来自内置目录（`manifest.LORAS`）、用户注册表（`<models_root>/loras/registry.json`）以及每个已下载文件
旁的 `lora.json` 标记。composable LoRA（style、character、motion、effect）以 `--lora id[:scale]` 堆叠，每次请求最多四个。
采样 adapter 是模型组件，由 `--sampler-preset` 选定。

## 生成

推理环境要求 Python 3.12，安装时固定使用 `transformers==5.26.0`、`huggingface-hub==2.5.0` 和 `diffusers==0.43.0`。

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

`--memory-plan`、`--attention-backend` 是硬件策略（server 中仅启动时生效）；权重由模型及其组件选项决定。结果 JSON 会写明
实际运行的内容：模型、补全后的选项值，以及每个角色对应的组件。

## Server

```bash
bin/server run --provider minimax-h3 --model minimax-h3-fl2va-pruned --sampler-preset lightx2v-turbo-4step \
  --lora fal-realism-people --state-file /tmp/h3.json --parent-pid $$ --transport tcp
```

协议 `video-generation-v1`：`POST /v1/video/generations`，`GET`/`DELETE` `/v1/video/generations/{id}`。
组件选项（包括 `--sampler-preset`）是 load option：server 的每个请求都用启动时选定的 adapter 采样。
composable LoRA 在启动时预加载；请求可以调整其权重，但不能新增 id。并发为 1。

请求中的 `extra_body.modoforge.num_inference_steps` 可覆盖 Euler 预设的默认步数。同一服务可使用同一套权重依次生成 4 步和 7 步的视频。CLI 的结果 JSON 记录 `sampler_preset` 和实际的 `num_inference_steps`。
