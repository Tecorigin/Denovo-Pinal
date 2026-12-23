# Denovo-Pinal SDAA 适配与优化记录

本文件记录 `adapt/sdaa` 分支在 T100（LoongArch64，TECO SDAA）上运行
T2struct-15.5B + SaProt-T/O 推理的适配改动、性能优化、验证结果和已知限制。
部署/安装步骤见同目录的 [SDAA_INFERENCE.md](SDAA_INFERENCE.md)。

## 0. 结果速览

- 目标环境：单进程、单物理卡（4 个逻辑设备 `sdaa:0..3`），T5 encoder 在 `sdaa:0`，
  GPT-2 40 层按 `14/13/13` 切到 `sdaa:1/2/3`。
- 9 个真实用例（Actin、5 条 ADH prompt、PETase、H protein、GFP），`B=5`、
  默认 `max_length=1024 / min_length=64` 自然采样至 EOS：
  - 模型加载一次 **22.99s**；
  - 9 用例端到端合计 **334.6s**，平均 **37.2s/用例**，范围 **16.5–53.6s**；
  - T2struct 在 Actin（489 tokens）上 **49.91s ≈ 102ms/token**，初始基线约
    **361ms/token**，token 级约 **3.5×** 加速；
  - SaProt 5 条序列准备/生成 **7.79s → 0.86s**（约 9.1×）。
- 数值等价性（teacher-forcing，9 用例 × 5 样本 × 381 token）：logits top-1
  一致率 **≥99.24%**，PETase / H protein / GFP **max_abs=0 逐位一致**；
  graph decode 与 eager 同前缀 64 步 top-1 一致率 **99.06%–100%**。
- CUDA 兼容：`get_device()` 自动探测 CUDA/SDAA/CPU；所有 SDAA 专属路径
  （`t2s_ext`、`SDAAGraph`、TCCL、pipeline device map）均有运行时判断与回落。
- 多卡服务化：单机 8 个 Pinal GPU worker（每 worker 4 个逻辑设备 = 1 张卡）
  注册到统一 manager，Gradio 前端支持命名任务队列、并发调度、按任务分组结果与
  序列长度展示，详见 §11。

## 1. 环境与版本

| 项 | 值 |
|---|---|
| 主机 / 容器 | `10.71.12.64`（node064，LoongArch64）/ Docker 容器 `Denovo-Pinal` |
| Python | 3.12（`/home/py312/bin/python`，`source /opt/tecoai/setvars.sh`） |
| PyTorch | 2.12.0 |
| Torch-SDAA | 4.0.0a3+git11c180c |
| SDAA Runtime / Driver | 4.0.0 / 4.0.0 |
| TecoBLAS / TCCL / TecoDNN | 4.0.0a0 / 4.0.0 / 4.0.0 |
| transformers / tokenizers / huggingface-hub | 4.39.0 / 0.15.2 / 0.36.2 |
| numpy / scipy | 1.26.4 / 1.17.0 |
| SDAA 扩展包 | `packages/sdaa/t2s_ext-0.1.0-64-cp312-cp312-linux_loongarch64.whl`、`packages/sdaa/tecoblas-2026.12.10-1.lns23.loongarch64.rpm` |

依赖清单见 `requirements-sdaa.txt`。注意：**不要**在 SDAA 环境安装 `requirements.txt`
（其中固定 CUDA 版 torch）；`torch` / `torch_sdaa` 由 TECO 镜像提供。

## 2. 代码改动一览

### 2.1 新增文件

| 文件 | 作用 |
|---|---|
| `utils/device_utils.py` | 统一加速器抽象：`get_device` / `get_device_type` / `device_count` / `set_device` / `synchronize` / `empty_cache` / `autocast`，兼容 CUDA、SDAA、CPU |
| `utils/fast_self_attn.py` | 自注意力静态 KV cache + 单 token 精简 decode（`T2S_FAST_SELF`） |
| `utils/fast_cross_attn.py` | 跨注意力 K/V 按请求缓存、复用、head-major 3D bmm 与跳过重复设备搬运（`T2S_FAST_CROSS`） |
| `utils/fast_decode_graph.py` | 按 stage 的固定形状 `SDAAGraph` decode 图，含分桶、懒捕获、扩容、重置与 eager 回退（`T2S_GRAPH_DECODE`） |
| `utils/fast_prepare.py` | SDAA 上的 PADDING_BF16 打包/范围校验加速与 scaled 权重重挂 |
| `utils/tccl_p2p.py` | 基于 TCCL send/recv 的跨逻辑设备异步拷贝封装，失败自动回退 `.to()` |
| `utils/tp_shard.py`、`models/gpt2/tp_model.py` | 单进程多设备张量并行原型（`PINAL_T2STRUCT_TP`，实验性，默认关闭，见 §8） |
| `requirements-sdaa.txt` | SDAA 环境依赖锁定 |
| `sdaa/SDAA_INFERENCE.md` | SDAA 推理部署说明（baseline） |
| `sdaa/SDAA_ADAPTATION.md` | 本文档：适配与优化记录 |
| `sdaa/validation/*.py` | 端到端性能与精度复现脚本 |
| `app/common/worker_pool.py` | Manager 侧 worker 注册表：按 `service` 筛选、原子预留、心跳/TTL 健康检查与等待超时 |
| `app/common/worker_runtime.py` | Worker 运行时状态（idle/busy）、心跳注册与 `/health` 快照 |
| `app/scripts/launch_pinal_workers.sh` | 单机启动 manager + N 个 Pinal worker（默认 8 个，每个占 4 个逻辑设备） |
| `app/scripts/stop_pinal_workers.sh` | 按 pid 文件停止上述 worker 池 |

### 2.2 修改文件

| 文件 | 改动 |
|---|---|
| `models/gpt2/modeling_gpt2.py` | 用 `device_utils` 替换写死的 `torch.cuda.*`；设备前缀按后端生成；层间/阶段边界迁移走 `_p2p_copy`（TCCL，带兜底）；接入 cross-attn fast path；接入 graph decode 采样入口并异常回退 eager；移除对 `torch.cuda.amp.autocast` 的直接依赖 |
| `utils/design_utils.py` | safetensors/legacy `.bin` 分片加载与 meta 初始化；`T2struct` 多设备 pipeline 计划；SDAA 上 `t2s_ext` 各种 patch 与 warmup 校准/恢复；fast cross/self 安装；T5 encoder LRU 缓存；SaProt 输入按 64 对齐动态裁剪/padding；SaProt/TCCL/pipeline 环境开关 |
| `app/common/evaluate_utils.py` | ProTrek 评估使用 `get_device()` / `empty_cache()`，不再写死 CUDA |
| `app/backend/server_manager.py` | 统一调度 `/design` 与 `/SequenceDesign`：按服务路由、空闲 worker 预留、排队等待、请求超时与错误透传 |
| `app/backend/workers/pinal_worker.py`、`saprot_worker.py` | 启动后加载模型并向 manager 注册；周期心跳、`/health` 健康接口、单 worker 同时只接一个任务 |
| `app/frontends/pinal_app.py` | 任务队列看板、重复提交、并发调度、按任务名分组结果、序列长度列、单条/全部清除、TSV 下载与页面样式重做 |
| `app/frontends/saprot_app.py` | 适配 manager 调度、worker 注册参数与健康检查 |
| `app/config.py`、`app/.env.example` | 新增 manager / worker 池 / 前端并发与超时配置 |
| `app/README.md` | 补充 worker 池、启动脚本与前端任务队列说明 |
| `README.md` | 增加 SDAA 文档入口 |
| `.gitignore` | 忽略本地实验/归档目录（`_j36_crosskv/` 等）与 `*.bak*` |

## 3. 适配要点

### 3.1 设备抽象与自动选择

- `get_device()` 优先 `PINAL_DEVICE` 环境变量（`cuda` / `sdaa` / `cpu`），否则检测
  CUDA → SDAA → CPU。
- 设备字符串统一为 `cuda:N` / `sdaa:N` / `cpu`；`modeling_gpt2` 的 `device_map`
  不再假设 `cuda:` 前缀。
- `empty_cache` / `synchronize` / `set_device` / `autocast` 按后端分发；无 SDAA 时
  `torch_sdaa` 导入失败不会影响 CUDA/CPU 路径。

### 3.2 T2struct 加载与多设备 pipeline

- 大模型（T2struct-15.5B）用 `torch.device("meta")` 建模型，再按 safetensors 分片
  流式加载到目标设备，避免宿主机内存峰值；legacy `.bin` 仍支持（拆分分片合并后
  不删除源文件）；meta buffer（causal mask、`masked_bias`、`position_ids` 等）
  按设备重新实例化。
- pipeline 计划（`_build_t2struct_pipeline_plan`）：
  - `lm`（T5 encoder）放 `sdaa:0`；
  - GPT-2 各层按剩余逻辑设备均匀切分，默认 4 个逻辑设备时为
    `sdaa:1: 0..13`、`sdaa:2: 14..26`、`sdaa:3: 27..39`；
  - 可用 `PINAL_T2STRUCT_GPT_STAGES` 覆盖每个 stage 的层数（需与设备数一致且总和为 40）。
- `PINAL_T2STRUCT_PIPELINE=auto` 时，仅对 15.5B（或 gpt2-huge）且单设备显存
  < 34GiB 启用 pipeline；`1/0` 可强制开/关。
- 加载后初始化 `utils.tccl_p2p`（设备列表 `[0,1,2,3]`）。若 TCCL 不可用，拷贝
  回退到同步 `.to()`；阶段边界的前向迁移使用封装 `_p2p_copy`。
- 所有 pipeline 计划在 `load_T2struct_and_tokenizers` 中只做一次；`load_pinal`
  继续返回原有的 6 元组接口，未改变上游调用方式。

### 3.3 T2struct 在 SDAA 上的执行装配顺序

`load_T2struct_and_tokenizers` 在 SDAA + `T2S_GEMM=padd` 时的顺序：

1. `t2s_ext.patch_conv1d()`：把 Conv1D 权重打包为 PADDING_BF16，调用
   `hgemm_bias_padding`；
2. `T2S_PATCHES=1` 时调用 `t2s_ext.patch_cross_kv(model)`（40 层 cross K/V 复用）；
   本地 `fast_self_attn` 开启时不再安装 wheel 的 `patch_kv_cache`，避免两套 KV cache 冲突；
3. `prepare_padding_fast`（`PINAL_FAST_PAD_PREP=1`）：权重打包 + 范围校验移到 SDAA，
   比原版 CPU 校验快约 5×；
4. 校准 warmup（临时关闭 graph）：跑 `max_length=4` 的生成，检测会被范围判定拒绝的层，
   随后 `t2s_ext.restore_padding_fallbacks(model)` 把越界层恢复为普通 BF16 权重；
   期间用 `torch.random.fork_rng` 保存/恢复 RNG 状态（4 张逻辑设备）；
5. `PINAL_SCALED_RESTORED=1`：对 warmup 中回退到普通权重的层，用 2 的整数次幂缩放
   输入（默认 `PINAL_SCALED_RESTORED_POW=8`，bf16 下精确）重新挂上打包路径，性能
   比 `addmm` 快约 5.6×（实测通常 17–18 个 module，约 0.4s）；
6. 安装 `fast_cross_attn`、`fast_self_attn`；清掉校准前可能捕获的 decode graph；
7. SaProt 加载到 `SAPROT_DEVICE`（默认与主设备一致）并可选择设备 0。

### 3.4 GPT-2 模型并行（`modeling_gpt2.py`）

- `device_map` 使用 `_accel_device_count()`；`first_device` / `last_device` 带后端前缀。
- `forward` 入口把 `input_ids` / `inputs_embeds` / `token_type_ids` /
  `position_ids` 搬到 `first_device`；层循环中仅在设备不一致时才搬
  `attention_mask` / `head_mask` / encoder states，避免每步无效拷贝。
- 每层 last layer 结束后搬到下一 stage 设备，使用 `_p2p_copy`。
- `lm_head` 前设置设备并搬 hidden states，之后恢复 `lm_head` 所在设备。
- 保留原 HuggingFace 行为：关闭 cross-attn fast path 或不在模型并行时仍走原路径。

### 3.5 SaProt 输入按 64 对齐

`SaProtPrepareGenerationInputs` 在原 `max_length=1024, truncation=True,
padding="max_length"` 语义之后，按当前 batch 最长有效蛋白长度做右侧裁剪/补齐：

- `valid_width = longest_protein + 1`
- `attention_width = ceil(valid_width / 64) * 64`
- `protein_width = attention_width - 1`

因此实际输入宽度可以小于 1024（最大可比 `max_length` 大 63），Attention 宽度在
SDAA 上为 64 的倍数。**必须保持 right padding**；`protein_width` 与原逻辑
`attention_width - 1` 一致。默认 SaProt 仍为 bf16、`sdaa:1`（`SAPROT_DEVICE` 可改）。

### 3.6 T5 encoder 缓存

`T2structPrepareGenerationInputs` 增加按 `(desc, id(tokenizer))` 键控的 LRU（最多 4 条）
缓存；服务中同一描述重复提交可跳过 T5 encoder，返回前向仍会传给 decoder。
`T2S_ENC_CACHE=0` 可关闭。

## 4. 优化项与实测

> 采样是随机过程，单次总耗时受生成长度影响；跨配置对比以 **ms/token**、
> 同 seed 控制变量或 teacher-forcing 为准。表中前 8 项为加载/单请求推理优化，
> 第 9 项为端到端汇总，最后两项为服务层并发优化（提升整机吞吐与可观测性，不改变单请求延迟）。

| 优化项 | 开关 / 文件 | 关键点 | 实测效果 |
|---|---|---|---|
| Pinned + 异步权重加载 | `utils/design_utils.py` | pinned host buffer + 分片异步 H2D，校验挪到设备侧 | 加载 **77s → 22.1s** |
| SDAA 侧 PADDING 校验 | `utils/fast_prepare.py` (`PINAL_FAST_PAD_PREP=1`) | 用 bf16→fp32 精确转换 + fp64 列归约，替代 CPU 两次全量扫描 | `prepare_padding` **43.7s → 8.1s**；整体加载约 23s（权重搬运 ~7s、tokenizer ~1.4s、打包校验 ~8.1s、warmup ~2.3s、SaProt ~1.7s） |
| `T2S_AUDIT=1` | t2s_ext wheel + `T2S_AUDIT_PERIOD=16` | 可信层跳过逐调用范围扫描，按周期采样审计 | T2struct Actin B=5 **137.32s → 75.16s（-45.2%）** |
| `T2S_GEMM=padd` + `patch_conv1d` | `utils/design_utils.py` + t2s_ext | Conv1D 预打包 PADDING_BF16，小 M 直调 `hgemm_bias_padding` | 小 M 投影显著加速；配合 warmup 恢复 + scaled 重挂保证数值 |
| cross K/V 复用 | `T2S_PATCHES=1` / `utils/fast_cross_attn.py` | 40 层 cross K/V 按请求缓存；跨 `generate()` 复用；head-major 3D bmm `[H,M,D]×[H,D,L]`；不再每步搬 encoder 状态 | 短测新增 patch 约 **-4.6%**（209→200ms/step）；完整 fast cross 约 **-7%~-21%**；数值逐位一致 |
| 静态 self-attn KV + 精简 decode | `utils/fast_self_attn.py` (`T2S_FAST_SELF=1`，默认开) | 每层预分配 `[B,H,cap,D]` K/V，原地写、返回切片，省 `torch.cat`；单 token 解码跳过 causal mask | 同 seed **75.22s → 71.53s**（197.9→188.3ms/token），E2E 82.97→79.32s；`FAST_SELF_STATS layers=40 reuses=15120 capacity=384`；逐位一致 |
| SaProt 64 对齐 | `utils/design_utils.py` | 动态宽度向上取 64 倍数，right padding | SaProt **7.789s → 0.860s（约 9.1×）** |
| Decode graph | `utils/fast_decode_graph.py`（`T2S_GRAPH_DECODE=1`，默认开） | 3 个 pipeline stage 各自捕获 `SDAAGraph`；按 `(B 桶, encoder L 桶)` 懒捕获；self KV cap 1024 + 固定 additive mask；cross KV 按 64/128 桶 padding；采样在 Python 中（图外）；cap 按需 128→256→512→1024 增长 | 同 seed 控制变量 **1.8–1.9×**（greedy B=1：163.4→91.6 ms/token）；Actin B=5/624 tok 65.89s ≈ 105.6ms/token（eager 177.9ms/token）；捕获/增长每次约 0.7s |
| 9 用例端到端 | 全量优化默认开启 | 见 §5.1 | Actin T2struct 49.91s/489 tok ≈ **102ms/token**；E2E 51.08s；9 用例合计 334.6s |
| 8 worker 池 + manager 调度（服务层） | `app/common/worker_pool.py`、`worker_runtime.py`、`server_manager.py`、`launch_pinal_workers.sh` | 单机 8 个 Pinal worker（每 worker 4 逻辑设备 = 1 张卡）；worker 心跳、`/health`、TTL 回收；manager 按 service 原子预留、无空闲时排队等待 | 8 卡同时服务 8 个任务，整机吞吐约 **8×**（此前单 worker 仅用 1 卡）；6 任务并发实测多数 37–60s 全部完成，串行需 300s+；单请求延迟不变 |
| 前端任务队列与并发（服务层） | `app/frontends/pinal_app.py`、`app/config.py` | 命名任务、重复次数拆并发队列项、状态机（排队/运行/完成/失败）、排队位置/worker/耗时/实际序列长度、按任务名分组结果、单条/全部清除、TSV 下载；Gradio 事件并发 `PINAL_FRONTEND_CONCURRENCY=32`（原写死 6），派发并发 `PINAL_FRONTEND_DISPATCH_CONCURRENCY=8` | 支持多标签页/多任务并发压测与可视化；长序列任务（如 889aa，约 90s）可定位；2s 自动刷新 |

### 4.1 被证伪/细节

- `T2S_GRAPH_CAP_BUCKETS=1024` 直接从 1024 捕获：819 tokens 跑到 96.82s
  （118.2ms/token），反而慢于按需增长；保持默认 128→256→512→1024。
- 早期 graph 原型（未配合 static KV/分桶，单步 211ms）慢于 eager 188ms，
  说明“只消 host 下发但每层 53 个 kernel 未减少”时不划算；后续结合静态 KV 与
  固定形状捕获后才取得 1.8–1.9×。
- `T2S_PATCHES` 中的 `patch_kv_cache` 与 `fast_self_attn` 同时开会冲突，代码会在
  `use_fast_self=True` 时显式跳过 wheel 的 kv_cache。

## 5. 验证结果

### 5.1 9 用例端到端性能（默认全量优化，B=5）

模型加载 `LOAD_SEC = 22.989s`（单独计费），其余为单用例端到端：

| 用例 | T2struct | SaProt | E2E | 结构 token | 平均序列长度 |
|---|---:|---:|---:|---:|---:|
| actin | 49.907s | 0.862s | 51.075s | 489 | 401 |
| adh_1 | 37.686s | 0.740s | 38.735s | 388 | 325 |
| adh_2 | 36.780s | 0.659s | 37.745s | 382 | 329 |
| adh_3 | 36.743s | 0.592s | 37.641s | 381 | 316 |
| adh_4 | 36.753s | 0.599s | 37.659s | 381 | 319 |
| adh_5 | 36.835s | 0.627s | 37.769s | 382 | 321 |
| petase | 52.406s | 0.856s | 53.598s | 510 | 419 |
| h_protein | 15.735s | 0.406s | 16.473s | 168 | 133 |
| gfp | 23.042s | 0.485s | 23.864s | 241 | 236 |

- 9 用例 E2E 合计 **334.6s**，平均 37.2s；另做固定 380 步 flush 对比（Actin 37.24s / PETase 39.67s），稳定。
- 初始未优化基线（同一环境口径）：Actin B=5 约 380 tokens 时加载 22.18s、
  T2struct 137.32s（361.4ms/token）、SaProt 7.73s、E2E 145.06s（含加载 167.24s）。

### 5.2 精度：全量优化 vs 原始未优化（teacher-forcing）

固定输入序列，B=5、381 token，比较 logits、NLL 与 top-k 一致率：

| 用例 | max_abs | mean_abs | top1_same | top5_same | kl_mean | nll_diff |
|---|---:|---:|---:|---:|---:|---:|
| actin | 2.00 | 0.03894 | 99.265% | 97.585% | 2.04e-4 | 0.0476 |
| adh_1 | 1.25 | 0.04197 | 99.895% | 97.060% | 1.26e-4 | 0.1799 |
| adh_2 | 1.75 | 0.04249 | 99.843% | 97.638% | 1.07e-4 | 0.3192 |
| adh_3 | 2.75 | 0.04321 | 99.948% | 97.480% | 9.77e-5 | 0.0156 |
| adh_4 | 1.25 | 0.04185 | 99.948% | 97.533% | 6.09e-5 | 0.2052 |
| adh_5 | 2.25 | 0.04240 | 99.843% | 96.798% | 1.40e-4 | 0.2230 |
| petase | 0 | 0 | 100% | 100% | 0 | 0 |
| h_protein | 0 | 0 | 100% | 100% | 0 | 0 |
| gfp | 0 | 0 | 100% | 100% | 0 | 0 |

- 全部用例 top-1 一致率 ≥99.24%；NLL 差值摊到每 token ≤0.00084；
  PETase / H protein / GFP logits **逐位一致**。
- 差异来源为 bf16 舍入与不同 kernel 归约顺序，不是逻辑分支变化。

### 5.3 Graph decode vs eager（同前缀，64 步，B=5）

| 用例 | max_abs | mean_abs | top1_same | kl_mean | kl_max |
|---|---:|---:|---:|---:|---:|
| actin | 2.0 | 0.05254 | 100% | 2.22e-4 | 0.0031 |
| adh_1 | 2.0 | 0.05797 | 100% | 6.49e-5 | 0.00394 |
| adh_2 | 1.75 | 0.05713 | 100% | 1.43e-4 | 0.0269 |
| adh_3 | 2.25 | 0.06276 | 100% | 1.27e-4 | 0.0176 |
| adh_4 | 1.5 | 0.05705 | 100% | 8.79e-5 | 0.0105 |
| adh_5 | 1.0 | 0.05729 | 100% | 7.44e-5 | 0.00361 |
| petase | 1.125 | 0.03337 | 99.0625% | 1.05e-3 | 0.072 |
| h_protein | 1.125 | 0.05741 | 99.375% | 3.20e-4 | 0.00596 |
| gfp | 1.75 | 0.06932 | 99.0625% | 1.37e-3 | 0.114 |

- 全部用例 top-1 一致率 **≥99.06%**，未出现非有限值（`nonfinite_e=0`）。
- 说明：本题输出 vocab 只有 25，默认 `top_k=40` 等价全分布；极小 logits 差异在
  随机采样下会于第 60–300+ token 处引发 token 翻转，导致整条序列不同。这属于
  随机采样的正常敏感性；精度结论应以 teacher-forcing 与同前缀 logits 为准。
  同 seed greedy 380 token 可逐位一致。

## 6. 环境变量速查

| 变量 | 默认 | 作用 |
|---|---|---|
| `PINAL_DEVICE` | 自动（CUDA→SDAA→CPU） | 强制后端：`cuda` / `sdaa` / `cpu` |
| `SDAA_VISIBLE_DEVICES` | — | 逻辑设备可见列表；本机单卡用 `0,1,2,3` |
| `PINAL_MODEL_ROOT` | `weights/Pinal` | 模型根目录 |
| `T2struct_NAME` | `T2struct-1.2B` | 推理用结构模型名，15.5B 设为 `T2struct-15.5B` |
| `PINAL_T2STRUCT_PIPELINE` | `auto` | `auto`/`1`/`0`，大模型多设备分片 |
| `PINAL_T2STRUCT_GPT_STAGES` | 空（均匀） | 覆盖每个 stage 层数，如 `20,20`（需与设备数匹配） |
| `SAPROT_DEVICE` | 同主设备 | SaProt 所在设备，如 `sdaa:0` |
| `PINAL_TCCL` | `1` | `0` 关闭 TCCL 跨设备拷贝，回退 `.to()` |
| `PINAL_T2STRUCT_TP` | 关 | 实验性 TP；`1/true/yes/on` 打开（见 §8） |
| `PINAL_T2STRUCT_TP_DEGREE` | auto | TP 度 |
| `T2S_GEMM` | 空 | 设为 `padd` 启用 PADDING_BF16 打包路径（仅 SDAA） |
| `T2S_PATCHES` | `0` | `1` 启用 t2s_ext `patch_cross_kv`（SDAA 限定） |
| `T2S_AUDIT` / `T2S_AUDIT_PERIOD` | `0` / `16` | t2s_ext 采样审计开关与周期 |
| `T2S_FAST_SELF` | `1` | 静态 self-attn KV；`0` 关闭 |
| `T2S_FAST_CROSS` / `T2S_FAST_CROSS_MAX_TOKENS` / `T2S_FAST_CROSS_BMM` | `1` / `256` / `1` | 跨注意力缓存与 3D bmm |
| `T2S_GRAPH_DECODE` | `1` | decode graph；`0` 关闭 |
| `T2S_GRAPH_DECODE_B` / `T2S_GRAPH_L_BUCKETS` | `1,5` / `64,128` | graph 的 B / encoder L 分桶 |
| `T2S_GRAPH_CAP_BUCKETS` / `T2S_GRAPH_MAX_LEN` | `128,256,512,1024` / `1024` | KV 容量增长与上限 |
| `T2S_KV_MAX_LEN` | 0（自动） | self KV 最大长度（与 `T2S_PATCHES` 共存时） |
| `T2S_ENC_CACHE` | `1` | T5 encoder 输出 LRU 缓存 |
| `PINAL_FAST_PAD_PREP` | `1` | SDAA 侧 PADDING 校验加速 |
| `PINAL_SCALED_RESTORED` / `PINAL_SCALED_RESTORED_POW` | `1` / `8` | warmup 回退层的 scaled 重挂 |

（`T2S_AUDIT` 由 `t2s_ext` wheel 读取，不在仓库源码内。）

Web 服务 / 前端相关（详见 §11）：

| 变量 | 默认 | 作用 |
|---|---|---|
| `PINAL_FRONTEND_HOST` / `PINAL_FRONTEND_PORT` | `127.0.0.1` / `7860` | Pinal Gradio 前端监听地址与端口 |
| `MANAGER_HOST` / `MANAGER_PORT` | `0.0.0.0` / `7861` | 统一 FastAPI manager 监听地址与端口 |
| `PINAL_MANAGER_URL` / `SAPROT_MANAGER_URL` | `http://127.0.0.1:7861` | 前端/worker 访问 manager 的地址 |
| `PINAL_WORKER_START_PORT` | `7862` | 多 worker 池的起始端口（依次 7862…） |
| `PINAL_WORKER_COUNT` / `PINAL_WORKER_START_DEVICE` | `8` / `0` | 启动脚本的 worker 数量与起始逻辑设备 |
| `PINAL_WORKER_DEVICE_ENV` | `SDAA_VISIBLE_DEVICES` | 启动脚本传给每个 worker 的设备列表环境变量名 |
| `PINAL_WORKER_ADVERTISE_HOST` | 自动取本机 IP | worker 注册到 manager 时广播的地址 |
| `PINAL_WORKER_HEARTBEAT_INTERVAL` / `PINAL_WORKER_HEALTH_INTERVAL` | `5.0` / `2.0` | 心跳与健康探测间隔（秒） |
| `PINAL_WORKER_TTL` | `15.0` | worker 心跳过期回收时间（秒） |
| `PINAL_WORKER_WAIT_TIMEOUT` / `PINAL_WORKER_REQUEST_TIMEOUT` | `600` / `1800` | 等待空闲 worker / 单次推理请求超时（秒） |
| `PINAL_FRONTEND_CONCURRENCY` | `32` | Gradio 事件并发上限（原写死为 6） |
| `PINAL_FRONTEND_DISPATCH_CONCURRENCY` | `8` | 前端同时派发到 manager 的请求数，建议等于 worker 数 |
| `PINAL_FRONTEND_REQUEST_TIMEOUT` | `1800` | 前端请求 manager 的超时（秒） |


## 7. 复现与验证

基础运行（容器内，仓库根目录）：

```bash
source /opt/tecoai/setvars.sh
export SDAA_VISIBLE_DEVICES=0,1,2,3
export PINAL_DEVICE=sdaa
export PINAL_MODEL_ROOT=/path/to/Pinal
export T2struct_NAME=T2struct-15.5B
export PINAL_T2STRUCT_PIPELINE=auto
export T2S_GEMM=padd
export T2S_PATCHES=1
export T2S_AUDIT=1
export PROTREK_MODE=off
python - <<'PY'
from utils.design_utils import load_pinal, PinalDesign
models = load_pinal()
...
PY
```

默认即开启：`T2S_FAST_SELF`、`T2S_FAST_CROSS`、`T2S_GRAPH_DECODE`、`T2S_ENC_CACHE`、
`PINAL_FAST_PAD_PREP`、`PINAL_SCALED_RESTORED`。

验证脚本位于 `sdaa/validation/`（路径已改为仓库相对，脚本自动 `chdir` 到仓库根）：

```bash
# 单用例 Actin B=5 端到端
python sdaa/validation/benchmark_pinal.py

# 9 用例性能（输出 JSON）
python sdaa/validation/bench_all_cases.py --mode perf --out /tmp/perf_opt.json

# 9 用例 380 步 teacher-forcing 精度（先产出结构文件，再分别跑优化/参考路径，最后比较）
python sdaa/validation/bench_all_cases.py --mode acc --out /tmp/acc_opt_380.json
python sdaa/validation/acc_tf.py --structures /tmp/acc_opt_380.json --outdir /tmp/tf_opt
# 参考路径设置 T2S_GEMM= T2S_PATCHES=0 T2S_AUDIT=0 T2S_FAST_SELF=0 T2S_FAST_CROSS=0 \
#   T2S_GRAPH_DECODE=0 PINAL_FAST_PAD_PREP=0 PINAL_SCALED_RESTORED=0 后：
python sdaa/validation/acc_tf.py --structures /tmp/acc_opt_380.json --outdir /tmp/tf_ref
python sdaa/validation/compare_tf.py --ref /tmp/tf_ref --opt /tmp/tf_opt

# graph vs eager 逐 token logits（输入为性能 JSON）
python sdaa/validation/graph_acc.py --cases-json /tmp/perf_opt.json --out /tmp/graph_acc.json
```

详细说明见 `sdaa/validation/README.md`。

## 8. 尝试但未采用 / 已回退的方案

| 方案 | 结果 | 状态 |
|---|---|---|
| 张量并行 TP4（`PINAL_T2STRUCT_TP` + `tp_shard.py`/`tp_model.py`） | 数值一致，但单进程多卡 launch 开销导致 **0.63s/step**，慢于原 pipeline 0.181s/step；即使 4 进程也仅 ~0.18–0.19s/step | 保留 opt-in 代码仅供实验，**默认关闭，不建议开启** |
| pipeline 并行/TCCL 通信 | TCCL send/recv 已接入且 logits/序列逐位一致，但跨 stage 同步搬运仅约 1.2ms/step，端到端无收益；删同步还会卡死 | 保留 `PINAL_TCCL=1` 默认兜底，不作为加速手段 |
| 20+20 两 stage 切分 | T2struct 72.07→70.3s（约 -2.3%），但生成后每卡仅剩约 2GiB，长输出/大 batch OOM | 已回退 |
| graph 预捕 cap=1024 | 118.2ms/token，比按需增长慢 | 已证伪，保持增长 |
| SaProt fp16 / `sdaa:0` / microbatch=16 | 存在精度与显存风险，未纳入默认；64 对齐收益已足够 | SaProt 默认冻结 bf16 + `sdaa:1` |
| 全模型 FP16 | residual 峰值超 FP16 范围 | 不做 |
| 同事 `pinal_fast` 引擎整体移植 | 应用层重写 decode + 融合 C kernel + 图捕获，未直接移植；仅吸收了通用等价思路（静态 KV、head-major bmm、graph） | 不移植 |

## 9. CUDA 兼容性

- `utils/device_utils.py`：`get_device()` 有 CUDA 用 CUDA，否则用 SDAA；
  `PINAL_DEVICE` 可强制。
- SDAA 专属路径均有 guard：
  - `t2s_ext` / `T2S_GEMM=padd` / `T2S_PATCHES` 仅在 `get_device_type() == "sdaa"` 启用；
  - `SDAAGraph` 非 SDAA 返回不可用，自动走 eager；
  - TCCL 仅在 SDAA 初始化，否则 `_p2p_copy` 回退 `.to()`；
  - pipeline `device_map` 使用 `cuda:` / `sdaa:` 泛化前缀。
- 纯 PyTorch 优化在 CUDA/SDAA 均可用，也可逐项关闭：
  `T2S_FAST_SELF=0`、`T2S_FAST_CROSS=0`、`T2S_GRAPH_DECODE=0`。
- CUDA 环境只安装 `requirements.txt`，**不要**安装 `torch_sdaa` / `t2s_ext`；
  模型为 bf16，建议 A100/H100 或 30 系以上。
- 限制：本阶段只有 SDAA 实机，CUDA 侧为静态代码审查（未见逻辑阻塞），尚未在 CUDA 硬件上实跑验证。

## 10. 已知限制与备注

- 推理基准基于单机单卡 4 逻辑设备、单 prompt `B=5` 采样（前端「每次数量」只改变
  串行轮数 `ceil(num/5)`，单轮永远是 `B=5`；如改成其它批大小，graph decode 在非
  `1,5` 桶会自动回退 eager）。多请求并发已由单机 8 worker 池支持（每卡 1 个 Pinal
  worker），但单 worker 内仍串行处理单个请求，未做服务层合批。
- Graph decode 默认 B 桶 `1,5`、encoder L 桶 `64,128`，超出时走懒捕获或回退 eager；
  KV 容量上限 1024，捕获增长时首次请求会有约 0.7s 级初始化开销。
- `T2S_AUDIT=1` 的采样审计区间内，越界输入最多可能造成 `T2S_AUDIT_PERIOD-1`
  次调用出现 Inf；本仓库在 warmup 后调用 `restore_padding_fallbacks` 并重挂
  scaled 权重，若输入分布变化大可设 `T2S_AUDIT_PERIOD=1` 做逐调用精确检查。
- `packages/sdaa/` 含两个二进制包（约 16MB），是 LoongArch/T100 环境的必要依赖。
- 本地实验产物（`_j36_crosskv/`、`_backup_*`、旧 `.bak`）已归档到忽略目录，
  不进入版本管理；需要时从 `_j36_crosskv/_archive/` 找回。

## 11. Web 前端与多 worker 并发改造

在推理优化之外，本轮把单 worker 的演示页面改成了可并发压测的服务化入口，
提交记录：`cca8688`（worker 池 + 8 卡启动）、`c406467`（任务队列看板）、
`9f403ea`（序列长度列与页面美化）。

### 11.1 架构

```text
Gradio 前端 (7860, Pinal / 7720, SaProt)
        | HTTP
FastAPI manager (7861, 统一 /design 与 /SequenceDesign)
        | 按 service 筛选空闲 worker、原子预留、排队/超时
8 × Pinal worker (7862..7869)
  每 worker: SDAA_VISIBLE_DEVICES=4*i,4*i+1,4*i+2,4*i+3 (4 逻辑设备 = 1 张卡)
```

- 每个 Pinal worker 加载一份完整模型（T2struct-15.5B + SaProt-T），独立进程、
  独立端口；启动后向 manager 注册，周期心跳并暴露 `/health`。manager 通过
  `/workers` 返回 worker 状态（`idle/busy`、`healthy`、`served/failed` 等）。
- 请求到达 `/design` 或 `/SequenceDesign` 时，manager 按 `service` 筛选空闲
  worker 并原子预留；无空闲 worker 时排队等待直至空闲或超时，worker 异常/心跳
  过期会被回收。单 worker 同时只处理一个任务。
- 启动：`bash app/scripts/launch_pinal_workers.sh`（启动 manager + 8 worker，
  等待全部 healthy 后返回），停止：`bash app/scripts/stop_pinal_workers.sh`；
  页面：`bash app/scripts/launch_pinal_frontend.sh`（默认 0.0.0.0:7860）。
- Pinal 与 SaProt 前端共用同一个 manager（7861）；SaProt 独立前端仍在
  `app/frontends/saprot_app.py`（7720），本次未启动。

### 11.2 前端任务队列看板

- 每次提交是一个带名称的任务，可填「重复次数」将同一描述拆成多个并发队列项；
  同一任务名为同一描述批次，结果按任务队列名称分组展示。
- 状态机：`排队中` / `运行中` / `已完成` / `失败`，表格显示排队位置、worker id、
  耗时、序列条数与**每条采样的实际序列长度**（如 `[327, 315, 254, 51, 889]`）。
- 调度：Gradio 事件并发上限 `PINAL_FRONTEND_CONCURRENCY=32`（原写死 6）；
  manager 派发并发 `PINAL_FRONTEND_DISPATCH_CONCURRENCY=8`（= worker 数）。
  多标签页可同时提交，任务超过 worker 数会自动排队。
- 清除：`清除选中任务` 删除单条任务（未开始的队列项直接取消；运行中的仅从面板
  隐藏，底层请求仍会跑完并进入 manager 缓存）；`清除全部` 清空面板。支持下载
  全部结果为 TSV。页面每 2s 自动刷新队列与结果。
- 页面美化与布局重做：左侧提交区（任务名、输入、每次数量、重复次数、示例），
  右侧任务队列与 Worker 状态卡片，下方按任务分组的结果区。

### 11.3 并发实测与注意点

- 8 个 worker 全部 healthy 后可同时跑 8 个任务（每任务内部仍为 `B=5` 采样）；
  实测同时提交 6 个任务：多数 37–60s 完成，遇到 800–900 aa 长序列的 task5
  约 90s，属正常长度差异与各卡独立计算，非共享带宽或报错。
- 前端「每次数量」只影响 `num_rounds = ceil(num/5)`，不改变内部批大小 `B=5`；
  因此 §4 的推理优化全部照常生效。若未来把 `batch_size` 改成非 `1/5`，graph
  decode 自动回退 eager（正确但较慢），可在 `T2S_GRAPH_DECODE_B` 中增加对应桶。
- SaProt-T/O 独立前端可复用同一 manager，权重在同目录 `SaProt-T` / `SaProt-O`，
  但开启需占用逻辑设备；当前 8 张卡已全部分配给 Pinal worker，未并行启动。

### 11.4 启动步骤（后端 + 前端）

以下均在**容器内、仓库根目录**执行（本机即
`docker exec -it Denovo-Pinal bash` 后 `cd /data01/sunhn/Denovo-Pinal`）：

```bash
cd /data01/sunhn/Denovo-Pinal

# 0. 首次准备：生成 app/.env（已在仓库内的机器可跳过）
cp app/.env.example app/.env
# app/.env 至少确认以下项（当前 10.71.12.64 机器已配置好）：
#   PINAL_MODEL_ROOT=/data01/sunhn/Pinal-checkpoint-modelscope
#   T2struct_NAME=T2struct-15.5B
#   PINAL_DEVICE=sdaa
#   PINAL_T2STRUCT_PIPELINE=auto
#   T2S_GEMM=padd
#   T2S_PATCHES=1
#   T2S_AUDIT=1
#   T2S_AUDIT_PERIOD=16
#   PROTREK_MODE=off
#   PINAL_FRONTEND_HOST=0.0.0.0
#   PINAL_FRONTEND_PORT=7860
#   PINAL_WORKER_COUNT=8
#   PINAL_DEVICES_PER_WORKER=4
#   PYTHON_BIN=/home/py312/bin/python

# 1. 启动后端：manager (7861) + 8 个 Pinal GPU worker (7862..7869)
#    脚本会自动 source /opt/tecoai/setvars.sh，并等待 8 个 worker 全部 healthy
bash app/scripts/launch_pinal_workers.sh

# 2. 确认后端状态（8 个 design worker, healthy=true, state=idle）
curl -s http://127.0.0.1:7861/workers

# 3. 启动前端：Gradio（读取 app/.env，监听 0.0.0.0:7860）
bash app/scripts/launch_pinal_frontend.sh

# 4. 浏览器访问
#    http://<本机IP>:7860 （本机/隧道：http://127.0.0.1:7860）
#    从外部 SSH 转发可用：ssh -L 7860:127.0.0.1:7860 sunhn@10.71.12.64

# 5. 停止后端 worker 池（manager/frontend 可按 pid 或 pkill 停止）
bash app/scripts/stop_pinal_workers.sh
```

说明：

- `launch_pinal_workers.sh` 先启动 manager（若 7861 未监听）再依次启动 8 个
  worker，每个 worker 通过 `SDAA_VISIBLE_DEVICES` 分配 4 个逻辑设备（= 1 张卡），
  端口从 `PINAL_WORKER_START_PORT` 依次递增；单个 worker 加载模型约 23s，
  脚本默认等待超时 300s。
- `launch_pinal_frontend.sh` 复用同一个 manager（已监听则不会重复启动），
  `PINAL_FRONTEND_HOST=0.0.0.0` 才能从本机外访问；若 `.env` 里写了
  `SSH_HOST`，脚本还会自动建反向隧道。
- 日志：`app/logs/pinal_worker_0..7.log`、`app/logs/pinal_frontend.log`、
  `app/logs/server_manager_7861.log`；端口占用/启动失败优先看这几处。
- 只启动单个 worker 调试可用 `bash app/scripts/launch_pinal_worker.sh`；
  SaProt 独立页面需另起 `launch_saprot_worker.sh` + `launch_saprot_frontend.sh`
  （默认前端端口 7720，当前未启动，占用逻辑设备前需先腾卡）。
- 前端队列相关并发由 `PINAL_FRONTEND_CONCURRENCY`（Gradio 事件并发）和
  `PINAL_FRONTEND_DISPATCH_CONCURRENCY`（同时派发数，建议 = worker 数 8）
  控制。
