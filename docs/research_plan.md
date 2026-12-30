# OPD 与 RSI 研究计划

在固定标注和算力预算下，哪些题值得请教师示范，哪些题适合用学生自己的正确解法训练，什么时候可以减少监督？

以 [PR #7](https://github.com/Ben3892/nano_model_experiment_framework/pull/7) 合并版本 [27d14c8](https://github.com/Ben3892/nano_model_experiment_framework/commit/27d14c8f7e49bf88f311a9a5cea0eaf7232f617e) 为起点。冻结 Qwen3.5-4B 教师，学生为 Qwen3.5-0.8B。下文的 OPD 在采样轨迹上做逐 token 蒸馏，RSI 用 GSM8K 验证器筛选学生回答，再混入金标做 SFT。本计划的实验均待执行，阈值和预算是首轮提案。

| 顺序 | 要区分的解释 | 最小实验 | 决定下一步的证据 |
| --- | --- | --- | --- |
| E1 · 先做 | 新增可解题、重复答对，还是输出更完整？ | 对齐历史逐题记录，零训练 | 新增与丢失题数、共同可解题的正确次数、截断分布 |
| E2 · 权重与数据 | OPD 改善了训练起点，还是改善了自训练数据？ | 两份冻结数据，四组单轮 SFT | 换权重和换数据各自的增益及交互 |
| E3 · 教师纠错 | 教师独立解题强，接着学生的错误还能做对吗？ | 从同一推理前缀分别续写，零训练 | 按错误位置划分的纠错增益 |
| E4 · 按题选择 | 学生掌握程度和教师纠错能力能否改善预算分配？ | 与固定流程、等配额随机分配比较 | 新确认集上的准确率、覆盖和每卡时收益 |

E1 后可并行开展 E2 和 E3。先确认哪种信号能预测收益，再决定是否实现 E4 的动态分配。

## 研究起点

下表按 PR #7 的历史 blind 汇总表换算。每题采样 6 次，共 250 题。题数和次数由公布的百分比取整反推，尚待原始记录复核。

| 学生 checkpoint | 采样 pass@1 | pass@6 | 至少答对一次的题数 | 正确回答数 / 1,500 | PR 报告的 `no_eos` |
| --- | ---: | ---: | ---: | ---: | ---: |
| ② Seed SFT | 19.67% | 41.60% | 104 | 295 | 54 |
| ③ Seed → RSI | 26.47% | 51.60% | 129 | 397 | 63 |
| ④c 学生轨迹 OPD | 25.07% | 51.60% | 129 | 376 | 91 |
| ④d 混合轨迹 OPD | 26.60% | 54.00% | 135 | 399 | 113 |
| ⑤ ④c → RSI | 27.53% | 52.40% | 131 | 413 | 50 |

按表中口径，② → ④c 净增 25 道可解题。④c → ⑤ 只净增 2 道，正确回答却多了 37 次，同时 `no_eos` 少了 41 次。净增 2 道也可能来自新增 20 道、丢失 18 道。先查题目更替和输出截断，再判断稳定性是否提高。

实际选型要比较 **⑤ 与 ③**。两者按反推的次数相差约 1.07 个百分点（16/1,500），需直接计算配对区间。PR 中 ⑤ 相对 ② 的 +7.87 个百分点回答的是另一个问题。④d 只作探索性候选，不能根据旧 blind 的排名将它改为主基线。

## E1 · 逐题复盘

找回各次 [RSI 运行](../src/rsi/run_round.py) 的 `run.json`、`initial_checkpoint.json`、`round_001/decision.json` 和下列记录。根据权重指纹识别模型，核对候选轮次和晋级状态。

| 记录 | 用法 |
| --- | --- |
| `dev_initial.samples.jsonl`、`round_001/dev.samples.jsonl` | 同一轮更新前后的逐次作答。首轮候选可能没有晋级 |
| `blind_initial.samples.jsonl`、`blind_best.samples.jsonl` | 仅供历史复盘。若首轮后还有更新，先确认 best 指向哪一轮。未晋级时可能只有 initial |
| `round_001/rollouts.jsonl`、`round_001/sft_train.jsonl` | 训练题池原始轨迹与筛选后数据，用于 E2。与评测题隔离 |

先用文末示例对账。缺原始记录时只对相同 checkpoint 补做 dev 推理，标注为新测量。缺 checkpoint 时保留缺口，汇总表无法还原迁移矩阵。

1. 核对题集哈希、题序、解码参数和采样种子。按 `id` 配对，检查每题的 `sample` 为 0–5 且无重复。缺失和重复单列，严格对比须覆盖同一完整题集。
2. 按答对次数 `c` 做 7×7 迁移矩阵。摘要分为 0、1–2、3–4、5–6 四档。0/6 只表示这批样本中未观察到正确解。
3. 分解正确次数变化。**新增题的正确次数 − 丢失题原有的正确次数 + 共同可解题正确次数的变化** 必须等于总变化。另报 6/6 退化题数。对同一 checkpoint 用独立采样种子重复一次，估计仅由采样产生的迁移。
4. 用 [GSM8K 判分器](../src/rsi/evaluate.py) 分列 `no_eos`、`too_long`、`unparseable`、`wrong`。主指标保留全部失败。对两个模型在同一批 dev 题上同步放宽生成上限至 384、总长度至 576，检查差距是否缩小，单列额外生成成本。

若新增覆盖超过重复采样波动，优先检查 E2 的题池扩展效应。若共同可解题的增益在放宽长度后仍保留，继续研究稳定性。若差距主要随长度预算消失，先查 EOS 和输出格式。若配对区间跨零且方向不稳，先增加独立采样，暂缓扩大训练规模。

## E2 · 分离权重收益和数据收益

令 S 为 ②，O 为 ④c。各自对相同的 800 道训练题采样，每题 6 次，`T=0.8`、`top_k=40`。用 [select_sft](../src/rsi/data.py) 去重，每题最多保留 1 条通过验证的回答。两套数据各生成一次，记录筛选前后的题目 ID、回答指纹和 token 数，冻结后供同列复用。

| 训练初始化 | S 生成的数据 | O 生成的数据 |
| --- | --- | --- |
| S | A · 普通 RSI | B · 只换数据 |
| O | C · 只换权重 | D · 同时更换 |

- **主要比较**　设 A–D 表示各组训练后同一 dev 集的采样 pass@1。数据效应看 `B−A` 和 `D−C`，权重效应看 `C−A` 和 `D−B`，交互项为 `(D−C)−(B−A)`。再报告各组相对自身初始化的增量，区分起点优势与更新收益。
- **匹配预算**　首轮各训练 35 步，batch 8、累积 2、序列长 384，LR `1e-5`、cosine、warmup 4 步。统一优化器初始状态、金标池和抽样规则，目标 replay 监督 token 占比 0.4。报告实际新样本和金标监督 token 数，等步数仍可能有长度差异。
- **区分覆盖和质量**　先用各自完整可解题池，再用共同答对的题目、相同金标样本和匹配长度的回答复验。只有完整题池有优势时，优先扩大题目覆盖。交集上仍有优势时，抽查正确解法的质量及风格。
- **决策**　若换数据的两项对照均为正且复验稳定，优先复用 O 生成的数据。若仅换权重稳定获益，保留 OPD 热启。若交互项显著为正，继续验证组合。若仅有一组均值领先，保留简单基线再复验。

**实现边界**　现有 `--reuse-rollout` 绑定初始化指纹，`--generator-mode frozen` 也使用本次运行的初始模型。交叉组 B/C 需将两份筛选数据独立导出，用 [src.train](../src/train.py) 的 `--init-from` 分别热启并统一评测。保留原缓存校验，分开记录生成者与训练初始模型的 SHA-256。

## E3 · 教师能否从学生的错误中恢复

**只做推理**　从训练题池分层抽取 100 题，每题固定一条学生轨迹。记录题目难度、学生答对次数和原回答结果。先独立标注首个可核实的推理错误及其位置，无法确定的样本单列。最终答错本身不能定位第一处错误。

1. 对每题保留 0%、10%、25%、50%、75%、90% 的推理 token。切分前去掉最终答案及 EOS，合并重复切点。另取首错前后两个切点做配对复核，避免将错误出现得晚与前缀较长混淆。
2. 教师和学生从完全相同的 token 前缀分别续写 3 次。固定模板、解码和剩余生成上限（每次最多 192 个新 token），保证总长度能容纳完整前缀和续写。拼接后统一判分，记录实际生成长度和截断。以空前缀和同长度无错前缀为对照。
3. 在首错后的前缀上，按题计算教师与学生的续写正确率差，再跨题平均。单列教师从头能答对、接续却失败的比例。抽查正确回答是否真的修正了原错误，分开报告最终答案正确率与人工确认的纠错率。

若教师从头答对但接续优势在首错后消失，E4 优先比较完整示范与错误前缀蒸馏。若接续优势稳定，保留学生轨迹监督。若优势只来自更长续写，先匹配长度复测。前缀构造和首错标注仍需补充，现有验证器只判最终答案。

## E4 · 按题分配训练方式

在训练题池上每轮重新采样 6 次。对学生 0/6 的题，教师独立采样 3 次，至少答对 1 次才进入教师指导候选。用 E3 的分组纠错率差判断接续优势，首轮仅在配对区间下界大于零时采用学生轨迹。先冻结下列规则，再用下一批独立样本评估。边界题可追加到 16 次做敏感性分析，单列成本。评测题不参与分配。

| 学生状态 | 教师信号 | 候选训练方式 |
| --- | --- | --- |
| 0/6 | 教师能独立解出，接续优势弱 | 用通过验证的教师完整示范，比较教师轨迹蒸馏 |
| 0/6 | 教师在相似错误前缀上有接续优势 | 在学生轨迹上做 OPD |
| 1–4/6 | 学生已有验证通过的轨迹 | RSI，每题最多一条正确回答 |
| 5–6/6 | 持续稳定 | 减少重复更新，留少量已验证样本回放 |
| 双方均未答对 | 缺少可靠监督 | 暂缓该题，记录下轮重测结果 |

将 E3 各固定前缀切点的续写增益按学生正确次数分组，对可用切点等权平均。人工首错标签仅用于诊断。用训练题分折估计，给每题分配策略时排除该题自身。第一轮冻结映射，第二轮再检验重新分配是否值得。需要额外实现题目级分配和教师示范筛选。

**对照顺序**　先比较固定 OPD → RSI、仅按学生分组和加入教师信号的方案。为每种分组方案配置随机对照，在符合该训练方式数据条件的题目间打乱分配，保持各方式的题数、监督 token、更新顺序和教师预算一致。若某个分组没有可互换的题目，单列该组，不把未改变分配的对照当成有效消融。补报全量 OPD、全量 RSI 的成本与准确率。所有组计入分组探测成本，按相同总卡时再比一次。

若分组优于随机但未超过固定流程，保留固定流程。若加入教师信号没有额外收益，优先采用较便宜的学生分组。只有通过独立确认的方案才扩展到新模型或新任务。

## 统一评测和预算

- **数据**　保存 [GSM8K 构建器](../src/datasets/gsm8k.py) 的 `manifest.json`、各切分指纹、tokenizer 和模型哈希。核对原始题目和规范化 prompt 互斥。按题分配只在训练池内使用答案做验证，分开统计教师与学生使用的金标推理题数、验证器可见的答案数和教师调用量。PR #7 的 384 道种子题、400 道 replay、800 道 rollout 与 README 快速示例的规模不同。缺原始清单时为新划分单独编号。
- **评测**　dev 200 题用于选型，探索时 `--skip-blind`。旧 blind 250 题已用于形成假设，只作历史复盘。另留从未参与训练、筛选和选型的确认集，锁定候选、基线和阈值后一次评测。若无独立确认集，结论限于探索。
- **协议**　`verifier=gsm8k`，`seq_len=384`，`max_new_tokens=192`，`--eval-samples 6`，`--eval-temperature 0.6`，`--top-k 40`。另跑贪心一次并单列。固定题序、采样批大小、padding 和随机种子。每题答对 `c` 次时，采样 pass@1 为 `c/6` 的题均值，pass@6 为 `c>0` 的题占比。不同采样次数的结果分表。
- **不确定性**　首轮用运行 seed 42，候选与基线再覆盖 43、44。记录实际训练和解码 seed。沿用 [promotion](../src/rsi/evaluate.py) 按 `family` 分层、按题配对 bootstrap 1,000 次，报告 95% 区间。每个 seed 单独报告，再汇总跨 seed 波动。对交互项同步重采样四组的同一批题。六次作答留在同一题内。
- **首轮决策线**　优先对比按题分配与固定 OPD → RSI，建议将 +1.0 个百分点设为值得复验的采样 pass@1 增量。候选须在 dev 上达到该值，配对区间下界大于零，pass@6 下降不超过 1 个百分点，并检查各难度组退化和 `no_eos`。确认时要求三组种子方向一致，按题对三组种子平均差做配对复核。以上是研究判据，单独记录现有 RSI 晋级规则的结果。
- **参数含义**　[OPD](../src/opd/run_opd.py) 的 `--replay-fraction` 控制从 replay 池抽取 rollout 提示词的概率，`--sft-alpha` 加权金标 CE。④c 复验起点采用 FKL、蒸馏温度 1.5、金标 CE 权重 0.15、提示词混入比例 0。RSI 的同名 `--replay-fraction` 控制筛选数据中金标监督 token 的目标占比。

| 试验 | 首轮预算估算 | 未计入部分 |
| --- | --- | --- |
| E1 | 已有档案只需 CPU。补测每个 dev checkpoint 上限 200 × 6 × 192 = 230,400 个生成 token | 重采样、贪心和放宽长度的对照 |
| E2 | 两份题池最多生成 2 × 800 × 6 × 192 = 1,843,200 token。四组共 4 × 35 × 8 × 2 × 384 = 860,160 个训练 token 槽位 | 上游 OPD、交集复验、评测和额外 seed |
| E3 | 100 × 6 个比例切点 × 2 个模型 × 3 次续写，最多 3,600 条 | 首错前后复核、人工标注 |
| E4 | 用 E2、E3 实测的生成和更新成本，预先固定各组总卡时上限 | 独立确认另列 |

训练槽位含 padding 和 prompt。分别记录有效监督 token、生成 token、教师前向 token、峰值显存和实际 GPU 小时。使用 `run_round` 时按计划显式设置 `--max-generated-tokens` 与 `--max-train-tokens`，计入初始及候选评测。日志缺失、题集指纹冲突、超预算、OOM 和非有限损失分别登记，排查后另开 trial，不把失败轮次当作零分。

### 每轮回填

每个试验组和 seed 各占一行。附运行配置、数据与权重指纹、逐题结果、`decision.json`（如有）和成本记录的位置。另记预期与实际的差异，避免只保留晋级轮次。

| trial / seed | 对照与唯一改动 | 预期 | 结果与配对区间 | 覆盖、截断与成本 | 产物、异常和下一步 |
| --- | --- | --- | --- | --- | --- |
| E1 / 历史 | ② → ④c、④c → ⑤、③ → ⑤ | 区分新增覆盖和重复答对 | 见 [Exp E 实测报告](EXP_E_MECHANISM_AND_ROUTING_ZH.md) | 384-tok 放宽保留 97.9%–100.0% 增益 | 已在零泄漏 `dev_v2 (200)` 完成 E1–E4 首轮受控实测（`confirm_v2` 保持封存） |
| E2 / 42–44 | `2×2`（`S/O × D_S/D_O`）+ 交集等长 | 分离权重热启与数据覆盖 | 总 `D−A = +8.06 pp [+5.44, +10.81]`；权重 `+6.19 pp`（77%）、数据 `+1.86 pp`（23%）、交互 `-0.28 pp` | `D` 3-seed `pass@1 = 29.36%`、`pass@6 = 54.67%` | 固定 `O` 热启作为 E4 共同起点 |
| E3 / 100 题 | 同前缀 4B 教师 vs 0.8B 学生续写 | 检验首错后纠错能力 | `pre_error +26.88 pp [+15.05, +39.78]`；`post_error 0.00 pp [-3.23, +3.23]`，真实纠错率 `0/87 = 0.00%` | 0% 原可解题首错后教师崩溃 `92.9%`（`0/6` 为 `100%`） | E4 对 `0/6` 禁用学生错前缀 OPD，改用教师 `0%` 独立完整示范 |
| E4 / 42–44 | 四臂等总卡时（`Arm 1/2/3/4`）+ 等步数 | 检验按题路由等卡时净收益 | 等卡时 `Arm 4 − Arm 1 = -1.33 pp [-3.92, +1.25]`、`Arm 4 − Arm 2 = +0.50 pp [-1.50, +2.53]`、`Arm 3 − Arm 1 = +0.81 pp [-1.53, +3.17]`；`Arm 4 pass@6 = 55.67%`（超 `Arm 1/3 +5.50/+6.33 pp` CI>0） | `Arm 1/3 eqtime` 263 步（`534–537s`）`no_eos=10–11`；`Arm 4` 40 步（`499s`）`no_eos=50` | 主门禁未过，揭示覆盖-锐化二元前沿，触发 `E4-v2` 两阶段融合 |
| E4-v2 / 42–44 | `E4-v2A`（`k=1` 贪心+内存两阶段）与 `E4-v2B`（两轮自举） | 合并覆盖扩张与在策略锐化，在 `dev_v2` 过双赢门禁 | `E4-v2A`（`35.03% / 59.00%`）超 `Arm 1/3 eqtime` **`+5.33 / +4.53 pp`** 且 `pass@6 +8.83 / +9.67 pp`（3/3，CI>0）；`E4-v2B`（`34.64% / 57.17%`）超两轮基线 **`+4.14 / +8.00 pp`**（3/3，CI>0） | `E4-v2A` 总 `503.2s <= 533.8s`（3/3 省 31s）；`E4-v2B` `922.5s <= 971.0s` | **`BOTH_V2A_AND_V2B_PASS_WIN_WIN`**；冻结 `final_lock.json`，锁定 `E4-v2A` 为主候选 |
| P2-2 / `confirm_v2 (300)` | 首次且唯一一次零触碰锁榜终测（21 权重全谱系） | 严格复现预注册主假设 `E4-v2A vs Arm 1 eqtime` | **`E4-v2A` `34.19% ± 0.89%` / `56.56% pass@6` / `36.22%` 贪心**，超 `Arm 1 eqtime` **`+2.87 pp [+0.94, +4.87]`**（3/3）、`pass@6 +4.78 pp [+1.67, +8.00]`、贪心 `+5.67 pp`；超 `Arm 3 eqtime` **`+5.52 / +10.56 pp`**；`E4-v2B` 超两轮基线 `+2.56 / +7.78 pp` | `S (16.56%) → O (25.33%) → Arm1 (31.31%) → E4-v2A (34.19%) → 4B Teacher (55.39%)`（弥合 45.4% 跨规模鸿沟） | **`CONFIRMED`**；主假设严格通过，`confirm_v2.jsonl` 维持 `0444` 完整性校验通过 |

### 后续消融与相关工作

- 若轨迹来源影响覆盖，固定温度与金标权重，先交叉比较 FKL / RKL 与学生 / 混合轨迹，再分别改变温度和金标权重。参考 [Entropy-Aware On-Policy Distillation](https://proceedings.mlr.press/v306/jin26e.html) 设计高熵 token 与等量随机 token 对照。
- [Sequential Beats Joint](https://aclanthology.org/2026.findings-emnlp.631/) 研究 OPD 与 RLVR。E1、E2 检查类似分工在验证后做 SFT 的流程中是否成立。[Meet Students Where They Are](https://arxiv.org/abs/2611.03133) 为 E3 的学生前缀实验提供对照思路。
- 等固定实验可复现后，再将策略选择引入 [AutoResearch](../src/research/run.py)，比较记忆引导与随机搜索达到同一 dev 目标所需的卡时。

## 附录 · 只读核对一对 dev 轨迹

先确认两侧的 `run.json` 使用相同题集指纹和评测协议。将开头两处路径换成数据目录和一次从 ④c 热启的 RSI 运行目录，即可核对首轮前后的变化。比较其它组时替换最后两个输入路径。示例只依赖 Python 标准库，不加载权重，不写文件。它检查记录完整性并给出描述统计，置信区间另算。

```bash
DATA=/path/to/gsm8k/data
RUN=/path/to/rsi-run
python -B - "$DATA/rsi/dev.jsonl" "$RUN/dev_initial.samples.jsonl" \
  "$RUN/round_001/dev.samples.jsonl" <<'PY'
import json
import sys
from collections import Counter

def records(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

ids = [row["id"] for row in records(sys.argv[1])]
if not ids or len(ids) != len(set(ids)):
    raise SystemExit("empty split or duplicate question ID")
expected = {(q, i) for q in ids for i in range(6)}

def read(path):
    seen, hits, counts = set(), Counter(), Counter()
    for row in records(path):
        key = row["id"], row["sample"]
        if type(key[1]) is not int or key not in expected or key in seen:
            raise SystemExit(f"{path}: unexpected or duplicate {key}")
        status = row["result"]
        if status not in {"correct", "wrong", "no_eos", "too_long", "unparseable"}:
            raise SystemExit(f"{path}: unknown result {status}")
        seen.add(key)
        hits[key[0]] += int(status == "correct")
        counts[status] += 1
    if expected != seen:
        raise SystemExit(f"{path}: missing {len(expected - seen)} samples")
    print(path, dict(counts), "pass@1", counts["correct"] / len(expected),
          "pass@6", sum(hits[q] > 0 for q in ids) / len(ids))
    return hits

a, b = map(read, sys.argv[2:4])
new = [q for q in ids if a[q] == 0 < b[q]]
lost = [q for q in ids if b[q] == 0 < a[q]]
common = [q for q in ids if a[q] and b[q]]
parts = (sum(b[q] for q in new), -sum(a[q] for q in lost),
         sum(b[q] - a[q] for q in common))
assert sum(parts) == sum(b.values()) - sum(a.values())
print("new, lost, common:", len(new), len(lost), len(common))
print("correct delta (new, lost, common):", parts)
print("6/6 regressed:", sum(a[q] == 6 and b[q] < 6 for q in ids))
matrix = Counter((a[q], b[q]) for q in ids)
print("rows = before 0..6, columns = after 0..6")
for i in range(7):
    print(*(matrix[i, j] for j in range(7)))
PY
```
