# Nano Model Experiment Framework

用同一个入口运行小模型预训练和 SFT，验证数据、下一 token 损失、验证集评估和 checkpoint 流程。PyTorch 后端复用仓库的 Dense GPT，Pai-Megatron-Patch 后端使用上游 Qwen3 预训练入口构建小型稠密模型。内置实验使用分开的合成训练集和验证集，无需下载模型权重或语料。

单机 GPU 的 Qwen3 预训练、权重转换和 GRPO 后训练入口见下文 [Megatron Bridge 与 verl](#bridge-verl)。

[OPD 与 RSI 研究计划](docs/research_plan.md) 从逐题回放开始，区分新增可解题与重复答对，再用权重和数据交叉实验、教师纠错测试决定每道题采用哪种训练方式。文末提供无需训练的迁移统计示例。已完成的完整零泄漏受控实测与一次性锁榜终测（`Exp E` 数据契约、`P1-2` Ridge 0-step 补偿止损、`E1/E2/E3` 因果解耦与前缀纠错悬崖、`E4-v1` 四臂等卡时对照、`E4-v2` 两阶段融合双赢门禁与 `P2-2 confirm_v2 (300)` 终极锁榜——`E4-v2A` 以更少卡时实现 `pass@1 +2.87 pp` 与 `pass@6 +4.78 pp` 显著双赢）见 [docs/EXP_E_MECHANISM_AND_ROUTING_ZH.md](docs/EXP_E_MECHANISM_AND_ROUTING_ZH.md)（驱动脚本位于 `scripts/exp_e/`）。

## PyTorch CPU 实验

在仓库根目录运行。已有 PyTorch 2.6 或更新版本时可以直接执行训练命令。

```bash
python -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu

python -m src.train --stage pretrain --output runs/torch-pretrain
python -m src.train --stage sft --init-from runs/torch-pretrain/checkpoint.pt \
  --output runs/torch-sft

python -m unittest discover -s tests -v
```

默认每阶段训练 40 步，序列长度 64，global batch size 4，学习率 0.001，seed 42。可通过 `--steps`、`--seq-len`、`--batch-size`、`--lr`、`--seed` 和 `--eval-batches` 调整。SFT 的 `--init-from` 加载同后端的预训练权重并初始化新的优化器。PyTorch 的可学习位置嵌入要求两阶段的序列长度一致。省略 `--init-from` 可单独检查 SFT 的数据和训练路径。

在 PyTorch 2.14.1 CPU（token-level 损失与确定性无放回验证）上运行默认实验得到以下合成验证集 loss。

| 阶段 | 初始 | 40 步后 |
| --- | ---: | ---: |
| 预训练 | 5.5768 | 1.4867 |
| SFT，加载预训练权重 | 2.5162 | 0.0350 |

## Pai-Megatron-Patch A800 实验

使用支持 BF16 的 NVIDIA GPU，例如 A800，以及包含 CUDA、NCCL、Triton、Transformer Engine 和编译工具的 Pai-Megatron-Patch 环境。此例的 tokenizer 使用 Transformers 4.57.6，JSON-SFT 加载器需要 Hugging Face Datasets。[上游 Qwen3 指南和 PAI 25.04 镜像](https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/qwen3/README.md)

```bash
git clone https://github.com/alibaba/Pai-Megatron-Patch.git ../Pai-Megatron-Patch
git -C ../Pai-Megatron-Patch checkout a098ca5acbdeaf7172ce0393fa309b39a77506db
git -C ../Pai-Megatron-Patch submodule update --init --depth 1 backends/megatron/Megatron-LM-250624

CUDA_VISIBLE_DEVICES=0 python -m src.train --backend megatron-patch \
  --patch-root ../Pai-Megatron-Patch --stage pretrain --steps 4 --output runs/patch-pretrain

CUDA_VISIBLE_DEVICES=0 python -m src.train --backend megatron-patch \
  --patch-root ../Pai-Megatron-Patch --stage sft --steps 4 \
  --init-from runs/patch-pretrain/checkpoint --output runs/patch-sft
```

适配器通过 `torch.distributed.run` 调用上游 `examples/qwen3/pretrain_qwen.py`，使用两个 Transformer 层、hidden size 128 和 TP/PP/CP=1。`--nproc-per-node` 默认为 1，可在单节点增大 DP。global batch 必须能被进程数整除，每个 rank 的 micro-batch 为两者的商。预训练输入通过 Megatron-Core 写为 `.bin/.idx`。SFT 用 Patch 的 JSON-SFT 加载器读取转换后的 `query` 和 `response`，并应用本地模板。两种后端共享语料与 SFT loss mask 语义，各自使用自己的模型结构、采样实现和 checkpoint 格式。

SFT 热启时，`--init-from` 指向含 tracker 的 `checkpoint/` 根目录。入口校验 `torch_dist` 产物，固定加载 iteration，并在训练完成后核对实际加载日志。可传 `--init-iteration` 显式断言 tracker 的预期值。上游 `--load` 仍指向本次 tokenizer，模型权重由 `--pretrained-checkpoint` 指定。

```bash
# CPU 上生成 1/2-rank 的预训练与 SFT 启动产物
bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/patch-prepare prepare

# 目标节点执行单卡 4 步/阶段、双卡 DP2 2 步/阶段
CUDA_VISIBLE_DEVICES=0,1 bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/a800-smoke all
# 已分配一张卡时，可把 all 换成 single、flash 或 fused；也可单独执行 dp2。
CUDA_VISIBLE_DEVICES=0 bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/a800-flash flash
```

各模式使用新输出目录。`prepare` 生成输入、tokenizer 和 `launch.json`，`summary.json` 标记为 `prepared`。实际 GPU smoke 检查 world size 和 DP 拓扑、连续且有限的 train loss、最终 valid loss、零 skipped/nan、`latest_checkpointed_iteration.txt` 及 `iter_*/` 下的 `common.pt`、`.metadata`、`*.distcp` 和 `metadata.json`。后者声明分片后端 `torch_dist`，适配器按锁定版本检查分片与公共存储后端及版本。热启还须看到日志读取指定父目录和 iteration，并成功将 SFT 计数重置为 0。失败先查 `*.console.log` 和运行目录的 `megatron.log`。初始化失败时核对 CUDA、TE 与 NCCL，权重加载失败时核对 `launch.json` 的 tokenizer、父 checkpoint 路径和迭代号。真实 A800 验收需在目标环境运行。

### 单卡验证已有 checkpoint 的原生 rollout

运行过上面的 `all` 后，可在一张 A800 上分别加载单卡和 DP2 的预训练产物。下面两条命令各启动一个单 rank worker，固定 seed 42，仅对一题生成一个样本。保留父运行目录里的 `config.json`、`launch.json` 与 `tokenizer/`。最后一个参数是预期的 tracker iteration，各次使用新的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/probe-dp1 \
  rollout runs/a800-smoke/dp1-pretrain/checkpoint 4
CUDA_VISIBLE_DEVICES=0 bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/probe-dp2 \
  rollout runs/a800-smoke/dp2-pretrain/checkpoint 2
```

检查 `probe.megatron.log` 中的父路径、iteration 和成功加载行，`probe.{launch,request,response}.json` 保存原始证据。通过时 `summary.json` 中 `status=sampled`、`checkpoint_metadata.iteration` 与预期一致，`sample.id=probe`、`sample.sample=0`。此项验收仅要求真实加载与生成，`wrong` 或 `no_eos` 均可通过。RSI 记录的 `file_sha256` 包含格式清单 `metadata.json`。

## 自定义数据和产物

成对传入 `--train-data` 和 `--valid-data`。预训练输入是 UTF-8 文本，每个非空行作为一篇文档并追加 EOS。SFT 输入是 UTF-8 JSONL，每行包含 `prompt` 和 `response` 字符串，例如 `{"prompt":"颜色是什么？","response":"蓝色"}`。SFT 对 response 和 EOS 计算损失，prompt 与 padding 均被 mask。按 UTF-8 字节计算长度，超过 `--seq-len` 时会报告对应行号。

每次实验使用新输出目录，保留训练和验证输入快照、`config.json`、`metrics.jsonl`、`summary.json` 及 checkpoint。Patch 训练另外保留 `megatron.log` 和 `launch.json`。两阶段分别在各自的验证协议下统计 loss。

## RSI 递归自训练

使用 Python 3.10 或更新版本。CPU demo 先用固定的算术样本训练种子模型，再用当前晋级 checkpoint 采样。控制器用整数答案判分，混入 replay，复用现有训练入口做下一轮 SFT，并在独立的 dev 集上决定是否晋级。

```bash
python -m src.rsi.run_round --demo --rounds 2 --output runs/rsi-demo
python -m src.rsi.run_round --demo --rounds 2 --generator-mode frozen --output runs/rsi-frozen
```

`frozen` 始终用种子权重生成数据，各轮 SFT 仍从该实验臂当前晋级权重开始。对照时核对两臂的实际训练和采样预算，以及触发提前停止的轮次。内置题目只有个位数加零和分开的标签，适合验证流程与 checkpoint 流转。

使用 PyTorch 2.7.1 CPU、固定配比和 seed 42 各跑四轮，两组各消耗 29,440 个训练 token 位置、7,680 个采样 token 位置。合成盲测的 `pass@1` 从种子模型的 15.00% 提升至递归组的 83.75% 和冻结生成器组的 71.25%。盲测仅含 10 道模板题。另一次把晋级门槛调至 20 个百分点，后两轮未达标，控制器停止并保留第二轮权重。

自定义实验通过 `--data-dir DIR --init-from WEIGHTS.pt` 指定初始 Torch checkpoint 和数据。该 checkpoint 的模型结构和 `--seq-len` 应与 Torch 训练入口一致。目录下有五个 JSONL 文件，每行形如 `{"id":"q01","family":"signed-add","prompt":"-3 + 2 = ?","answer":-1}`。同一个 ID、规范化 prompt 或题族不得跨 split 重用。

| 文件 | 用途 |
| --- | --- |
| `rollout.jsonl` | 采样 prompt，答案用于外部整数验证 |
| `replay.jsonl` | 固定的高质量监督样本 |
| `monitor.jsonl` | 训练期间记录 SFT validation loss |
| `dev.jsonl` | 每轮晋级判定 |
| `blind.jsonl` | 停止后比较初始与最终选定 checkpoint |

判分接受整数，或最后一行形如 `Final: -1` 的完整回复。采样序列需要 EOS，长回复需增大 `--max-new-tokens` 并留出上下文空间。每题最多入选两条不同的正确回复。触及新数据 token 上限时优先覆盖部分采样正确的题。Replay 比例按入库的有效监督 token 估算，`decision.json` 记录实际入库比例。

晋级要求 dev 的 `pass@1` 增益达到 `--min-gain`，按题配对 bootstrap 的置信区间下界大于零，各题族回退低于 `--max-regression`。评估同时记录 `pass@k` 和原本稳定题的退化情况。用 `--eval-samples 32` 或更高计算 `pass@32`。当正样本不足、连续未晋级、轮数或 token 预算触顶时停止。预算覆盖初始评估、训练轮次和最后的盲测。训练失败会保留此前晋级的 `best.json`。

使用 DSH 时，先在运行环境中配置 DSH CLI 和模型凭据，例如默认 DeepSeek API 路由使用 `DEEPSEEK_API_KEY`。Headless 模式接收聚合指标，通过 stdout 返回 JSON。控制器仅采纳 0.1–0.5 范围内的 `replay_fraction`，超时或无效 JSON 时沿用本轮比例。[DeepSeek Harness headless CLI](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/cli-help.md#dsh-headless)

```bash
python -m src.rsi.run_round --demo --rounds 3 --planner dsh --output runs/rsi-dsh
```

`run.json` 记录配置和数据哈希，`round_*/decision.json` 保存候选、生成器、父 checkpoint、入库统计与晋级依据，`best.json` 指向已晋级模型，`summary.json` 汇总 token 预算和盲测结果。默认 RSI 后端为 Torch CPU。使用 `--backend megatron-patch` 时，RSI 在单卡上以原生 Megatron 模型读取 `torch_dist` checkpoint。提供同一训练入口产生的算术 seed checkpoint 根目录与原运行目录中的 `config.json`、`launch.json` 和 `tokenizer/`。初始化时记录模型文件摘要。后续训练与 rollout 固定加载 iteration，tracker 漂移会报错。Patch 实际训练的 `supervised_tokens` 尚未采集，训练发生时该字段为 `null`，`train_token_slots` 仍按配置计入预算。

可用以下命令生成算术 fixture，并在分配到一张 A800 后训练种子模型及尝试一轮 RSI。输出目录均需为新路径。

```bash
python - <<'PYTHON'
from pathlib import Path
from src.rsi.data import as_sft, load_splits, make_demo, write_jsonl

data = Path("runs/patch-rsi-data")
data.parent.mkdir(parents=True, exist_ok=True)
make_demo(data)
splits, _ = load_splits(data, seq_len=64, max_new_tokens=4)
for split in ("replay", "monitor"):
    write_jsonl(data / f"sft-{split}.jsonl", map(as_sft, splits[split]))
PYTHON

CUDA_VISIBLE_DEVICES=0 python -m src.train --backend megatron-patch \
  --patch-root ../Pai-Megatron-Patch --stage sft --steps 100 \
  --train-data runs/patch-rsi-data/sft-replay.jsonl \
  --valid-data runs/patch-rsi-data/sft-monitor.jsonl --output runs/patch-rsi-seed

CUDA_VISIBLE_DEVICES=0 python -m src.rsi.run_round --backend megatron-patch \
  --patch-root ../Pai-Megatron-Patch --data-dir runs/patch-rsi-data \
  --init-from runs/patch-rsi-seed/checkpoint --rounds 1 --steps 4 --output runs/patch-rsi
```

查看 `round_001/rollouts.jsonl`、`training/megatron.log`、`dev.jsonl`、`decision.json` 与最终 `best.json`。采样日志及其启动参数和输入保存在同目录。如果 `stop_reason` 为 `insufficient_positive_coverage`，检查 rollout 中正确且带 EOS 的样本数与 prompt 覆盖后，再调整种子模型或采样预算。

## AutoResearch：跨运行的实验记忆

`src.research.run` 把现有 RSI 当作固定的实验执行器：先跑 baseline，再跑只改变
`replay_fraction` 的对照，复用同一 seed 下的初始化、rollout、训练与评测设置。
控制器只从允许的比例和 seed 中选下一次试验，不修改代码、不调用模型 API，也不会提交 GPU 作业。

```bash
# 只看下一项计划；不训练，不创建目录
python -m src.research.run --demo --workspace runs/research --ratios 0.5

# 最多执行两次：seed 42 的 baseline 和候选。stdout 为 JSON 报告
python -m src.research.run --demo --workspace runs/research --ratios 0.5 --max-trials 2

# 新进程读取同一记忆：跳过已试组合，从下一组 seed 继续
python -m src.research.run --demo --workspace runs/research --ratios 0.5 --max-trials 2

# 查看记忆中的历次实验协议，也可用 --inspect-scope SCOPE_ID 查看原始记录
python -m src.research.run --workspace runs/research --list-scopes
```

- **记什么**：`memory.sqlite3` 保存运行状态、可比协议、指标、预算和证据路径。
  每次运行的 `trials/.../plan.json` 记录选择理由和历史证据 ID，RSI 的
  `decision.json`、逐题 dev 结果及日志保留原始证据。失败、覆盖不足和无收益也保留。
- **怎么用记忆**：先探索没测试过的比例，再优先用新 seed 复验过门槛的候选；每次先补同
  seed 的 baseline。比较**候选** dev 指标，不比较可能保留了旧 checkpoint 的
  `best_dev`。实际入库比例相同、训练/采样 token 位置预算不同、初始化或 rollout 不同的
  对照不计入结论。
- **什么算经验**：至少两个 seed 的配对 `pass@1` 增益都达到 `--min-gain`（默认 2pp），
  且各题族均未回退超过 `--max-regression`（默认 2pp），才标记
  `replicated_dev_signal`。同时保留 pass@k 和重复作答指标供检查。这是同一 dev 集上的
  复验信号，不是独立外部验证，也不是统计显著性声明。
- **怎么隔离**：训练/生成预算、数据或初始权重内容、代码、Python/PyTorch 版本变化会
  开启新协议；不会把旧证据当成当前协议结果。`--ratios` 和 `--seeds` 可扩展而不清空历史。
  单次调用受 `--max-trials`、每次 token 上限和超时控制。失败组合不会自动重试；
  强制终止留下的 `running` 条目也不会自动重跑。记忆使用本机 SQLite，实验目录应与
  数据库一起保留，不建议放在不保证 SQLite 锁语义的共享文件系统。
- **用自己的数据**：用 `--data-dir DIR --init-from CHECKPOINT.pt` 替代 `--demo`，
  沿用上述 RSI 五份 JSONL 的契约。搜索会验证 blind 与其他切分不重叠，但**不会对 blind
  作答或读取盲测指标**。冻结方案后，应单独做最终盲测。当前只支持 Torch CPU 的 replay
  配比实验，不把合成算术的最优比例外推到真实任务。

### 用旧实验提出下一轮假设

更换训练步数、数据或初始权重后，可以指定同一工作区里的源协议。控制器从源协议取出每个 replay 比例的配对实验，按两个 seed 复现、单 seed 过门槛、未知或混合、未过门槛的顺序选择尚未探索的比例。只有研究问题、协议 schema 和 baseline 比例一致才能调用。目标协议一旦有可比较的本地结果，后续预测以本地结果为准。

下面的例子可在 CPU 上从头运行。第一次使用新的工作区；后续命令复用该目录。

```bash
python -m src.research.run --demo --workspace runs/replay-transfer \
  --ratios 0.5 --max-trials 4 > source-report.json
SOURCE_SCOPE=$(python -c 'import json; print(json.load(open("source-report.json"))["scope"])')

# 先比较同一个未运行的目标，观察 next_trial.hypothesis.candidate_ratio
python -m src.research.run --demo --workspace runs/replay-transfer --steps 19 --ratios 0.1 0.5
python -m src.research.run --demo --workspace runs/replay-transfer --steps 19 --ratios 0.1 0.5 \
  --recall-scope "$SOURCE_SCOPE"

# 执行新协议的 baseline 和第一个候选
python -m src.research.run --demo --workspace runs/replay-transfer --steps 19 --ratios 0.1 0.5 \
  --recall-scope "$SOURCE_SCOPE" --max-trials 2
```

每项试验在启动前把 `hypothesis` 存入 SQLite，记录要比较的比例、选择依据和是否预计通过目标门槛（`predicted_gate`，未知时为 `null`）。`source_evidence` 可追到源协议、变化的字段和原始配对 trial ID。目标的 `findings[].pairs` 记录本地实测增益；有明确预测及有效配对时，`prediction_matched` 显示预测是否兑现。用 `--inspect-scope` 可以在新进程中查看这段历史。

在 PyTorch 2.7.1 CPU 合成算术示例中，20 步时 0.5 相对 0.2 的 dev pass@1 在 seed 42 和 43 上分别提高 3.125 和 5.625 个百分点。改成 19 步后，冷启动计划先筛 0.1，调用源记忆的计划先复验 0.5。目标 seed 42 实测下降 1.25 个百分点，记录为 `prediction_matched=false`。这个例子验证了经验能改变实验顺序，也能被新的测量推翻。比较两种策略的样本效率还需要在相同总预算下分别运行完整搜索。

此设计借鉴 SIM 对优化过程保存理由、预测、观察与评估上下文的做法。这里的决策对象是固定候选集里的训练配比，预测由配对结果和预设规则生成。[Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856)

<a id="bridge-verl"></a>

## 用 Megatron Bridge 预训练，用 verl 做 GRPO 后训练

`scripts/external_train.py` 提供三个可独立运行的入口。示例选用 Qwen3-0.6B，单节点 BF16，预训练 TP=PP=CP=1；增加 GPU 时使用数据并行。Bridge 预训练按 Qwen3 配置随机初始化。导出时从指定 iteration 读取训练权重，使用同架构 HF 参考模型提供配置和 tokenizer。verl 也能直接使用已有的本地 HF causal LM，要求其 tokenizer 支持训练数据的 chat template。

| 入口 | 输入 | 成功产物（相对各自输出目录） |
| --- | --- | --- |
| `bridge-pretrain` | 显式选择 `--mock`，或用 Qwen3 tokenizer 预处理的 `.bin/.idx` 前缀 | `checkpoints/iter_NNNNNNN/`（含 `run_config.yaml` 和分片权重）及带解析 loss 指标的 `summary.json` |
| `bridge-export` | 上一行的具体 iteration 目录（支持 `--hf-model` 指定离线本地 HF 目录） | `hf/`，包含模型配置、tokenizer、单文件权重或分片及索引 |
| `verl-grpo` | HF 目录和训练/验证 Parquet | `checkpoints/global_step_N/actor/` 的各 rank 权重、`rollouts/`、`validation/` 和带 reward 指标的控制台日志及 `summary.json` |
| `verl-opd` | 词表对齐的 HF teacher/student 目录和训练/验证 Parquet | 同上 actor/`rollouts/`/`validation/` 产物，及记录五大 OPD 契约与蒸馏指标的 `summary.json` |

### 环境与数据

以下路径均从本仓库根目录解释。两套 GPU 软件栈建议放在各自兼容的环境中，使用该环境的 Python 启动相应阶段。普通 CPU 测试只需原有依赖。首次运行 Bridge 配方与转换需要能访问或已缓存 `Qwen/Qwen3-0.6B` 参考模型。

```bash
git clone --branch v0.7.0 --depth 1 https://github.com/NVIDIA-NeMo/Megatron-Bridge.git ../Megatron-Bridge
git clone --branch v0.7.0 --depth 1 https://github.com/verl-project/verl.git ../verl
```

- **Bridge 环境**使用与该 tag 匹配的 NeMo / Megatron Core、CUDA、Transformer Engine、NCCL 和 BF16 GPU。对已配好依赖的 Bridge 容器，可执行 `python -m pip install --no-deps -e ../Megatron-Bridge` 使安装包和 checkout 一致。真实语料用 Megatron-LM 的 `tools/preprocess_data.py` 生成 indexed dataset，tokenizer 与配方一致。当前入口按文档划分 98/1/1，需要足量文档供验证。仓库 Patch smoke 生成的 byte-token 语料有不同的词表。[Bridge 安装](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/v0.7.0#-installation) · [数据准备](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.7.0/docs/training/data-preparation.md)
- **verl 环境**使用兼容的 PyTorch、Ray、FSDP、vLLM、Datasets 和 PyArrow。在已配好 vLLM 依赖的 verl 容器中执行 `python -m pip install --no-deps -e ../verl`。下例使用官方 GSM8K 转换器，生成包含 chat `prompt`、`data_source=openai/gsm8k` 和 `reward_model.ground_truth` 的 Parquet。默认规则从回答中抽取 `####` 后的答案。有效训练样本应至少覆盖一个全局 batch。[verl 安装](https://github.com/verl-project/verl/blob/v0.7.0/docs/start/install.rst) · [GSM8K 转换器](https://github.com/verl-project/verl/blob/v0.7.0/examples/data_preprocess/gsm8k.py)

```bash
mkdir -p runs/gsm8k
python ../verl/examples/data_preprocess/gsm8k.py --local_save_dir "$PWD/runs/gsm8k"
```

### 启动与衔接

以下为单机单卡的四步 smoke。每个命令加 `--dry-run` 可在普通 Python 环境中只打印 JSON 计划（argv 和预期产物），无需 GPU、上游包或本地输入，也不会创建文件。实际执行时使用新的输出目录，查看 `launch.json`、`training.log` 与通过产物检查后写入的 `summary.json`。断点或失败的目录保留以供排查，重试指定新目录。

```bash
# 在 Bridge 环境运行。真实语料将 --mock 换为 --data-prefix /data/corpus_text_document
python scripts/external_train.py bridge-pretrain --bridge-root ../Megatron-Bridge \
  --mock --steps 4 --seq-len 512 --batch-size 8 --gpus 1 --seed 42 --output runs/bridge-pt

# 同一环境，单进程 CPU 严格导出上一步的第 4 步权重（离线集群可传本地目录给 --hf-model）
python scripts/external_train.py bridge-export --bridge-root ../Megatron-Bridge \
  --hf-model Qwen/Qwen3-0.6B \
  --checkpoint runs/bridge-pt/checkpoints/iter_0000004 --output runs/bridge-export

# 在 verl 环境运行。每个 prompt 采样 4 次，FSDP actor + vLLM rollout
python scripts/external_train.py verl-grpo --model runs/bridge-export/hf \
  --train-data runs/gsm8k/train.parquet --valid-data runs/gsm8k/test.parquet \
  --steps 4 --gpus 1 --batch-size 8 --rollouts 4 --seed 42 --output runs/verl-grpo

# 在 verl 环境运行 OPD 在线策略蒸馏（启动前强制校验 teacher/student tokenizer 对齐）
python scripts/external_train.py verl-opd --teacher-model /path/to/teacher-hf \
  --student-model runs/bridge-export/hf \
  --train-data runs/gsm8k/train.parquet --valid-data runs/gsm8k/test.parquet \
  --steps 4 --gpus 1 --batch-size 8 --rollouts 4 --objective reverse_kl \
  --temperature 1.0 --sft-alpha 0.0 --seed 42 --output runs/verl-opd

# 无 GPU 时一键打印四段 dry-run 计划；GPU 节点可将 dry-run 换为 bridge / grpo / opd / all
bash scripts/gpu_smoke.sh runs/gpu-smoke dry-run
```

单机 8 卡可将预训练或 GRPO 的参数改为 `--gpus 8 --batch-size 8`。实际显存需求取决于长度和 rollout 配置。四步 mock 权重用于检查格式和执行链路，通常不足以产生可学习的数学奖励。研究 GRPO 效果可直接把 `--model` 指向有数学作答能力的 HF checkpoint，检查每组 reward 的分布和独立验证集表现。示例消费官方 test split 作验收；调参时应另划 dev 并保留最终盲测集。

本地契约测试用模拟 worker 检查执行参数、父子路径、缺失分片、失败退出与输出目录复用。真实 GPU 作业需分别保留 Bridge 的 loss 与最终 iteration、HF 导出结果、verl 的 rollout/reward 和最终 actor 权重。现有 AutoResearch 继续按固定 Torch RSI 研究协议运行；这些外部入口可直接单独调用。

```bash
python -m unittest discover -s tests -p 'test_external_train.py' -v
```

## Sparse MoE 与 OPD（On-Policy Distillation）本地 CPU 实验

仓库已提供真正的教学级 **Sparse MoE** 模型（Top-K Router、SwiGLU Experts、负载均衡 auxiliary loss、KV Cache）以及端到端 **OPD 在线策略蒸馏**参考实现，均可在本地 CPU 验证并输出统一契约：

```bash
# Sparse MoE 预训练与 SFT（默认 --arch dense 向下兼容）
python -m src.train --stage pretrain --arch moe --num-experts 4 --top-k-experts 2 \
  --aux-loss-coef 0.01 --steps 20 --output runs/moe-pretrain
python -m src.train --stage sft --arch moe --init-from runs/moe-pretrain/checkpoint.pt \
  --steps 20 --output runs/moe-sft

# 完整断点续训（保存并恢复 optimizer / scheduler / RNG / 数据采样器状态）
python -m src.train --stage pretrain --steps 4 --output runs/pt-step4
python -m src.train --stage pretrain --resume-from runs/pt-step4/checkpoint.pt \
  --steps 4 --output runs/pt-step8

# OPD 在线策略蒸馏（冻结 teacher -> 蒸馏至较小 student，支持 reverse_kl / forward_kl / jsd）
python -m src.opd.run_opd --teacher-checkpoint runs/torch-sft/checkpoint.pt \
  --student-num-layers 1 --student-hidden-size 64 --student-intermediate-size 128 \
  --student-num-heads 2 --trajectory-mode student_on_policy --objective reverse_kl \
  --steps 20 --output runs/opd-cpu
```

`runs/opd-cpu` 会落盘 `opd_config.json`、`metrics.jsonl`、`checkpoint.pt` 与 `summary.json`，完整记录 `teacher`、`student`、`trajectory_source`、`tokenizer_alignment` 和 `distillation_loss` 五类契约，并在训练结束后断言 teacher 权重逐字节不变。详见改造实施与验收记录 [docs/implementation.md](docs/implementation.md)。

## HuggingFace CausalLM（Qwen3.5-0.8B-Base）单卡 / 多卡 SFT → OPD → RSI 全链路

仓库现已通过 `src/models/hf_model.py`（`--arch hf`）原生接入本地 HuggingFace CausalLM（如 `Qwen/Qwen3.5-0.8B-Base`），无需外部 Ray/vLLM 即可在单卡或多卡 GPU 上运行完整的 **SFT → OPD → RSI** 闭环，且产出的 HF 目录与 `scripts/external_train.py verl-opd` 契约完全兼容。

### 关键特性
- **统一 Prompt / SFT / Rollout 编码**：三阶段共享 `User: {prompt}\nAssistant: ` 模板与 `IGNORE = -100` 响应掩码，自动处理 `pad_token_id == eos_token_id` 场景下的显式 `attention_mask` 与 KV Cache 生成。
- **默认安全加载**：本地模型默认 `use_kernels=False` 与离线 `local_files_only=True`（可配合 `HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1` 避免算子拉取与 inductor 编译卡顿）。
- **OPD 一等公民级 Teacher / Student 设备放置与跨规模低显存优化**：
  - 使用 `--device auto` 或 `--device cuda` 且未单独指定角色设备时：检测到可见 GPU `>= 2` 时自动分离部署（Student 在 `cuda:0`、冻结 Teacher 在 `cuda:1`，`placement_mode="split_devices"`）；单卡机器自动因地制宜共置在 `cuda:0`（`placement_mode="colocated_single_device"`）。
  - 也可通过 `--student-device` 与 `--teacher-device` 显式指定异卡（`cuda:0` + `cuda:1`）或异构跨设备（`cuda:0` + `cpu`）；跨设备路由仅传输 masked response+EOS 位置 logits，避免 `device mismatch`。
  - **跨规模大词表低显存蒸馏与训练**：`HFCausalLM.forward_masked_logits` 在 `lm_head` 前按有效掩码切片隐藏态，避免实例化完整 `(B, T, 248320)` logits；`src/opd/losses.py` 提供自定义解析梯度分块 FP32 KL/JSD 与交叉熵（`--loss-chunk-size`，默认 `256`）；`src.train` 与 `src.opd.run_opd` 均支持 `--gradient-checkpointing`（HF 激活检查点）与 CUDA fused `AdamW`，单张 80GB A800 同卡共置 `Qwen3.5-4B` 冻结 Teacher + `Qwen3.5-0.8B` Student 峰值显存仅约 `23.4 GB`。
  - **SFT 热启学习率调度与无标签题池 + Replay 防漂移**：`src.opd.run_opd` 支持 `--lr-schedule {constant,cosine}` 与 `--warmup-steps`；当 `--sft-alpha 0` 或指定 `--replay-data` 时，`--train-data` 支持仅含 `prompt` 的无标签探索题池（如 `rsi/rollout.jsonl`），并可通过 `--replay-data`、`--replay-fraction`、`--sft-alpha` 混入金标样本串行反传防漂移。
- **原生 `src/opd` 与 `scripts/external_train.py verl-opd` 分工**：单机 1–2 卡实验优先使用本仓库原生 `src.opd.run_opd`（零 Ray/vLLM 依赖、开箱即用）；大规模多卡/多节点 FSDP + vLLM 吞吐扩展时，可将本仓库产出的标准 HF `checkpoint/` 目录直接传入 `scripts/external_train.py verl-opd`。

### 端到端运行示例（Qwen3.5-0.8B-Base）

```bash
export HF_HUB_OFFLINE=1
export TORCH_COMPILE_DISABLE=1

# 1) Stage 1: 单卡 BF16 SFT（产出标准 HF 目录 + nano_checkpoint.json + trainer_state.pt）
python -m src.train --stage sft --arch hf --hf-model /root/models/Qwen3.5-0.8B-Base \
  --device cuda:0 --amp bf16 --seq-len 128 --batch-size 4 --steps 40 --lr 5e-5 \
  --train-data data/sft_train.jsonl --valid-data data/sft_valid.jsonl \
  --output /tmp/qwen35-sft

# 可选：从 HF checkpoint 断点续训或热启
python -m src.train --stage sft --arch hf --resume-from /tmp/qwen35-sft/checkpoint \
  --device cuda:0 --amp bf16 --seq-len 128 --batch-size 4 --steps 10 --lr 5e-5 \
  --train-data data/sft_train.jsonl --valid-data data/sft_valid.jsonl \
  --output /tmp/qwen35-sft-resume

# 2) Stage 2: GPU OPD 在策略蒸馏（支持同规模或跨规模同词表 Teacher -> SFT 热启 Student）
# 单卡自动共置（1 GPU -> cuda:0 + cuda:0），多卡自动异卡分离（>=2 GPU -> cuda:0 + cuda:1）
python -m src.opd.run_opd \
  --teacher-checkpoint /tmp/qwen35-sft/checkpoint \
  --student-checkpoint /root/models/Qwen3.5-0.8B-Base \
  --device auto --amp bf16 --trajectory-mode student_on_policy --objective reverse_kl \
  --seq-len 128 --max-new-tokens 16 --batch-size 4 --steps 30 --lr 5e-5 \
  --lr-schedule cosine --warmup-steps 4 --gradient-checkpointing --loss-chunk-size 256 \
  --train-data data/sft_train.jsonl --valid-data data/sft_valid.jsonl \
  --output /tmp/qwen35-opd

# 跨规模无标签题池 OPD + 金标 Replay 防漂移示例（如 Qwen3.5-4B Teacher -> 0.8B SFT Student）
python -m src.opd.run_opd \
  --teacher-checkpoint /tmp/qwen35-4b-teacher/checkpoint \
  --student-checkpoint /tmp/qwen35-08b-seed-sft/checkpoint \
  --student-device cuda:0 --teacher-device cuda:0 --amp bf16 \
  --trajectory-mode student_on_policy --objective forward_kl --distill-temperature 1.5 \
  --train-data data/rsi/rollout.jsonl --valid-data data/sft_valid.jsonl \
  --replay-data data/rsi/replay.jsonl --sft-alpha 0.15 \
  --seq-len 384 --max-new-tokens 192 --batch-size 4 --grad-accum-steps 4 --rollout-batch-size 16 \
  --steps 60 --lr 2e-5 --lr-schedule cosine --warmup-steps 6 \
  --gradient-checkpointing --loss-chunk-size 256 \
  --output /tmp/qwen35-4b-to-08b-opd

# 多卡显式异卡分离示例（或单卡上使用 --teacher-device cpu 做异构跨设备路由）
python -m src.opd.run_opd \
  --teacher-checkpoint /tmp/qwen35-sft/checkpoint \
  --student-checkpoint /root/models/Qwen3.5-0.8B-Base \
  --student-device cuda:0 --teacher-device cuda:1 --amp bf16 \
  --trajectory-mode student_on_policy --objective reverse_kl \
  --seq-len 128 --max-new-tokens 16 --batch-size 4 --steps 30 --lr 5e-5 \
  --train-data data/sft_train.jsonl --valid-data data/sft_valid.jsonl \
  --output /tmp/qwen35-opd-split

# 3) Stage 3: GPU RSI 递归自改进闭环（KV Cache Rollout -> Verifier -> SFT -> Paired Bootstrap）
python -m src.rsi.run_round --arch hf --device cuda:0 --amp bf16 \
  --data-dir data/rsi_splits --init-from /tmp/qwen35-opd/checkpoint \
  --verifier integer --rounds 2 --steps 20 --seq-len 128 --batch-size 4 --lr 3e-5 \
  --samples 4 --eval-samples 4 --max-new-tokens 8 \
  --output /tmp/qwen35-rsi
```

### 真实任务数据集（GSM8K CoT）零泄漏切分、校验、批量采样与 AutoResearch

- **零泄漏数据构建 (`src.datasets.gsm8k`)**：读取本地 `openai/gsm8k`（或通用数学 QA JSONL/Parquet），清洗 `<<calc>>` 与异常行分隔符并统一 CoT + `#### <answer>` 格式，自动按 HF tokenizer 过滤超长样本，从官方 `train` 严格互斥切分 `sft_train`、`sft_valid`、`rsi/rollout`、`rsi/replay`（含完整 CoT `response`）、`rsi/monitor`，从官方 `test` 严格互斥切分 `rsi/dev` 与 `rsi/blind`，输出带 SHA-256 指纹的 `manifest.json` 与可选 `verl/{train,test}.parquet`。
- **防作弊数学校验器 (`--verifier gsm8k`)**：要求模型正常输出 EOS（未截断 `no_eos`）并在末行命中显式最终答案标记（`#### <ans>`、`Final: <ans>` / `Final Answer: <ans>` 或行末 `\boxed{<ans>}`），去除千分位逗号、货币/百分号修饰后做精确 `Decimal` 比对，拒绝从中间推理步骤抓取数字。
- **批量 KV-Cache 采样加速 (`--rollout-batch-size`)**：`HFCausalLM.generate_batch` 支持按长度稳定排序左填充合批（并可在 `HFCausalLM.forward` 自动补齐左填充 `position_ids`），同时提供 `--no-rollout-left-pad` 严格同长零填充回退。
- **STaR / ReST 去重与边界题均衡 (`--max-correct-per-prompt`)**：`src.rsi.data.select_sft()` 支持精确规范化文本去重与每题正样本上限控制（默认 `2` 向下兼容；传 `--max-correct-per-prompt 1` 可防止 6/6 全对简单题垄断梯度，聚焦 1/6 新攻克边界题），并在 `decision.json` 记录 `partially_correct_prompts`、`duplicate_correct_dropped` 与 `capped_correct_dropped`。
- **SFT 热启温和学习率与固定评测温度 (`--lr-schedule` / `--warmup-steps` / `--eval-temperature`)**：`src.rsi.run_round` 与 `src.research.run` 均支持将 `--lr-schedule {constant,cosine}` 与 `--warmup-steps` 透传至 `src.train`，并支持用 `--eval-temperature`（含 `0` 贪心解码）独立固定 `dev`/`blind` 评测协议。
- **AutoResearch SQLite WAL 记忆支持 HF 与 `(replay_fraction × temperature)` 联合搜索 (`src.research.run`)**：支持 `--arch hf`、`--device`、`--amp`、`--grad-accum-steps`、`--rollout-batch-size`、`--verifier gsm8k`、`--status`，以及 `--ratios` × `--temperatures` 二维网格联合搜索与综合 `leaderboard` / `best_arm` 排行榜输出；同 `(seed, temperature)` 下的不同 `replay_fraction` 试验臂自动共享首轮 HF Rollout 前缀缓存，不同 `temperature` 则严格隔离缓存键。

```bash
# 1) 构建零泄漏 GSM8K CoT 数据集（含 SHA-256 manifest）
python -m src.datasets.gsm8k \
  --input-dir /root/datasets/gsm8k_raw \
  --output-dir /root/datasets/gsm8k_sft_rsi_study/data \
  --tokenizer /root/models/Qwen3.5-0.8B-Base \
  --seq-len 384 --max-new-tokens 192 \
  --sft-train-size 1280 --sft-valid-size 128 \
  --rollout-size 400 --replay-size 320 --monitor-size 96 \
  --dev-size 200 --blind-size 250

# 2) 以 Stage 1 CoT SFT 为起点运行 AutoResearch (replay_fraction x temperature) 联合搜索
python -m src.research.run --arch hf --device cuda:0 --amp bf16 --verifier gsm8k \
  --data-dir /root/datasets/gsm8k_sft_rsi_study/data/rsi --init-from /tmp/qwen35-sft/checkpoint \
  --workspace /tmp/qwen35-gsm8k-research --baseline 0.2 --ratios 0.2 0.4 \
  --temperatures 0.5 0.8 --eval-temperature 0.6 --seeds 42 \
  --steps 35 --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
  --lr 1e-5 --lr-schedule cosine --warmup-steps 4 --max-correct-per-prompt 1 \
  --samples 6 --eval-samples 4 --top-k 40 --max-new-tokens 192 \
  --rollout-batch-size 200 --max-trials 4

# 3) 使用最优超参运行多轮 SFT-起点 RSI（含最终 blind 盲测）
python -m src.rsi.run_round --arch hf --device cuda:0 --amp bf16 --verifier gsm8k \
  --data-dir /root/datasets/gsm8k_sft_rsi_study/data/rsi --init-from /tmp/qwen35-sft/checkpoint \
  --rounds 3 --patience 2 --steps 35 --seq-len 384 --batch-size 8 --grad-accum-steps 2 \
  --lr 1e-5 --lr-schedule cosine --warmup-steps 4 --max-correct-per-prompt 1 \
  --samples 6 --eval-samples 4 --temperature 0.8 --eval-temperature 0.6 --top-k 40 \
  --max-new-tokens 192 --rollout-batch-size 200 --replay-fraction 0.4 --output /tmp/qwen35-gsm8k-rsi
```

## Qwen3.5 结构剪枝与跨规模 OPD 恢复实验

仓库提供针对 `Qwen3.5` 混合注意力架构（每 4 层为 `3 × linear_attention + 1 × full_attention`）的结构迁移、渐进残差门控与逐层异构 FFN 物理剪枝模块，配合匹配预算的 `Qwen3.5-4B → 0.8B` 混合轨迹 OPD 恢复及按题配对 bootstrap 审计：

- **核心模块**：
  - `src/models/qwen35_surgery.py`：整组增删层映射、SwiGLU 通道重要性排序与 Net2Wider/物理切片（同步维护线性/全注意力缓存槽位与绑定 embedding）。
  - `src/models/qwen35_progressive.py`：临时插回冻结层组与余弦残差门控（`FrozenGroup`），支持配合 `src.opd.run_opd(..., schedule=...)` 实现先渐退后硬导出。
  - `src/models/qwen35_layerwise.py`：基于 `config.json` 中 `ffn_intermediate_sizes` 重建物理非均匀 FFN 投影，`HFCausalLM.from_pretrained` 自动路由加载。
- **四轮受控实验入口与实测报告**：
  1. **等参数深宽搜索（24L×3584 vs 20L×4864 vs 28L×2560）**：`scripts/depth_width/run.sh`，详见 [docs/QWEN35_DEPTH_WIDTH_OPD_ZH.md](docs/QWEN35_DEPTH_WIDTH_OPD_ZH.md)。
  2. **整组删层 16 步渐进残差门控 A/B 对照**：`scripts/progressive/run.sh`，详见 [docs/QWEN35_PROGRESSIVE_PRUNING_AB_ZH.md](docs/QWEN35_PROGRESSIVE_PRUNING_AB_ZH.md)。
  3. **固定 24 层均匀 FFN 宽度剪枝（3584 / 3072 / 2560）**：`scripts/ffn_only/run.sh`，详见 [docs/QWEN35_FFN_ONLY_24L_ZH.md](docs/QWEN35_FFN_ONLY_24L_ZH.md)。
  4. **固定 24 层等参数预算（714.6M）均匀 3072 vs 逐层非均匀 FFN 剪枝 A/B**：`scripts/nonuniform/run.sh`，详见 [docs/QWEN35_NONUNIFORM_FFN_24L_ZH.md](docs/QWEN35_NONUNIFORM_FFN_24L_ZH.md)。

```bash
# 运行全部剪枝、结构手术与渐进门控 CPU 单元测试
python -B -m unittest discover -s tests -p 'test_*.py' -v

# 在单卡 GPU 上运行某轮完整复现（示例：固定 24 层均匀 FFN 剪枝）
export OLD=/path/to/qwen35_depth_width_run
export D=/path/to/gsm8k_exp_d
export OUT="runs/qwen35_ffn_only_$(date -u +%Y%m%dT%H%M%SZ)"
bash scripts/ffn_only/run.sh
```
