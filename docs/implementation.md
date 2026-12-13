# 改造实施清单（Implementation Plan）

- **目标仓库**：`nano_model_experiment_framework`
- **基线提交**：`368c3ca6a6253241a4e9fb08009fa9bad4837e97`（`main`）
- **文档定位**：面向工程落地的分期改造看板，所有问题、文件路径、符号名与行号均基于上述基线源码逐项核实。
- **使用说明**：本清单严格区分**当前基线可直接复现的命令**与**改造完成后方可执行的目标验收命令**；并按运行环境标注验证边界，避免把未实测或依赖外部 GPU/API 的环节误报为本地已通过。

---

## 1. 现状盘点与基线实测结论

### 1.1 仓库模块状态分级

| 类别 | 模块 / 文件 | 现状核实 |
| --- | --- | --- |
| **已实现主线** | `src/train.py`、`src/experiment_data.py`、`src/models/dense_model.py` | Torch CPU 字节级 Pretrain / SFT 与合成数据、验证评估、`.pt` checkpoint 保存。 |
| **已实现主线** | `src/megatron_patch_backend.py`、`scripts/a800_smoke.sh` | Pai-Megatron-Patch Qwen3 适配器、`torch_dist` 校验与 A800 冒烟脚本。 |
| **已实现主线** | `src/rsi/`（`data.py`、`evaluate.py`、`megatron_rollout.py`、`planner.py`、`rollout_smoke.py`、`run_round.py`） | 整数校验驱动的 RSI 闭环、分层 paired bootstrap 晋级、可选 DSH planner、单卡原生 Patch rollout。 |
| **已实现主线** | `src/research/`（`memory.py`、`run.py`） | 基于 SQLite 的单轮 Torch `replay_fraction` 对照记忆与跨 scope recall 调度。 |
| **已实现主线** | `scripts/external_train.py` | Megatron-Bridge v0.7.0 预训练、HF 导出与 verl v0.7.0 GRPO 启动封装。 |
| **坏代码 / 伪实现** | `src/loss/utils.py`（L3 `Functional` 大小写错导致 `ImportError`，L5-10 空函数）；`src/models/moe_model.py`（333 行，实为旧版稠密 `GPT` 副本，无任何 MoE 路由/专家逻辑） | 未被任何主线模块引用，但参与 `src/research/run.py:82-84` 全量源码哈希。 |
| **占位 / 空文件** | `src/models/mamba.py`（4 行仅 import）；`src/models/utils_attention.py`、`src/models/utils_ffn.py`、`src/models/utils_mtp.py`、`src/debug.ipynb`、`src/tools/save_checkpoint.py`（均为 0 字节，后者为未跟踪文件）；`src/data/`、`src/optimizer/`（空目录） | 无实质代码；空 `.py` 文件同样被 `src/research/run.py:82-84` 计入协议指纹。 |
| **规划未实现** | OPD（On-Policy Distillation，见 `README.md:267-269`） | 仅有路线图一句话说明，尚无代码模块、配置契约与测试。 |

### 1.2 基线实测事实（macOS 本地）

以下结果在基线 `368c3ca6` 上实际运行获得（执行前已确认未修改任何源码）：

1. **`tests/test_external_train.py` 在 macOS 下实测失败**：
   - 命令：`python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v`（`/usr/bin/python3` 3.9.6）
   - 结果：5 项中 4 通过、1 失败 —— `test_checkpoint_handoff_and_completed_run_contract`（`tests/test_external_train.py:39-88`）因 `root = Path(tmp)`（L41）未 `.resolve()`，在 macOS 下 `/var/folders/...` 与 `scripts/external_train.py:48-50` 解析后的 `/private/var/folders/...` 不匹配而报 `AssertionError`。**切勿将该命令误判为基线全绿。**
2. **全量单测在 Python 3.10.22 + `torch 2.14.1`（macOS）下实测失败**：
   - 命令：`<py310_with_torch> -B -m unittest discover -s tests -v`
   - 结果：26 项中 17 通过、2 `FAIL`、7 `ERROR`：
     - 2 处 `FAIL`：`test_external_train.py` 的 `test_checkpoint_handoff_and_completed_run_contract`，以及 `test_megatron_patch.py:119-141` 的 `test_dp2_prepare_checks_parent_and_launch_paths`（同样因 macOS `/var` vs `/private/var` 未 `.resolve()`）。
     - 7 处 `ERROR`：全部源于 Python 3.11+ 才引入的 `hashlib.file_digest`（`src/rsi/megatron_rollout.py:66`、`src/rsi/run_round.py:185`、`src/research/run.py:21`）。
3. **macOS 上 `scripts/a800_smoke.sh` 无法执行（含 CPU `prepare` 模式）**：
   - 命令：`realpath -m /tmp/nonexistent_test_path`
   - 结果：BSD `realpath` 直接报错 `realpath: illegal option -- m`，对应 `scripts/a800_smoke.sh:20`。
4. **未实测项（受本地硬件与外部依赖限制）**：
   - Python 3.11+ + `torch>=2.6` 下的全量 26 项单测（预计在修复 macOS `.resolve()` 前仍会在 `test_external_train.py` 和 `test_megatron_patch.py` 多处失败）；
   - NVIDIA BF16 GPU（A800）上的 `Pai-Megatron-Patch`、`Megatron-Bridge v0.7.0`、`verl v0.7.0` 真实训练与导出；
   - `dsh` CLI 与 DeepSeek API 真实调用。

---

## 2. 优先级、环境标签与阶段依赖

### 2.1 优先级定义

- **P0（阻塞修复）**：实测失败的单测、跨平台脚本报错、明确逻辑/异常漏捕缺陷、损坏/误导性代码、协议指纹与清理耦合。
- **P1（核心稳健与口径统一）**：训练/评估口径对齐、GPU 子进程组回收与超时保护、SQLite 僵死状态恢复、统计显著性检验、重复计算缓存与可观测性补齐。
- **P2（性能加速与工程化）**：KV Cache 与 EOS 早停、训练器通用化与断点续训、外部启动器解耦、多轨道契约统一、CI 门禁。
- **P3（架构扩展与路线图能力）**：通用 Verifier/Planner/多 Scope AutoResearch、MoE/Mamba 规范化、OPD 蒸馏完整链路。

### 2.2 验证环境边界标签

| 标签 | 所需环境 | 说明 |
| --- | --- | --- |
| `[ENV: CPU-STD]` | 任意 CPU + Python 3.11+ 标准库 | 无需 PyTorch、GPU 或网络，适合 `external_train` 契约、`a800_smoke.sh` 语法/路径、纯数据逻辑测试。 |
| `[ENV: CPU-TORCH]` | 任意 CPU + Python 3.11+ + `torch>=2.6`（及 `numpy`） | 本地全量单元测试、Torch 预训练/SFT、RSI `--demo`、AutoResearch `--demo`、mock Patch/DSH 测试。 |
| `[ENV: A800-PATCH]` | NVIDIA BF16 GPU（1~2 卡）+ `Pai-Megatron-Patch` (`a098ca5a` + `Megatron-LM-250624`) + TE/NCCL/`transformers`/`datasets` | 真实 Pai-Megatron-Patch pretrain/sft、DP2、单卡原生 rollout 与 Patch RSI 验收。 |
| `[ENV: GPU-BRIDGE-VERL]` | NVIDIA BF16 GPU + `Megatron-Bridge v0.7.0` 环境 + `verl v0.7.0` 环境（vLLM/Ray/FSDP）+ HF 参考权重与 GSM8K Parquet | 真实 `bridge-pretrain` -> `bridge-export` -> `verl-grpo` 端到端 GPU 验收。 |
| `[ENV: EXTERNAL-DSH]` | 本地 `dsh` CLI + `DEEPSEEK_API_KEY`（联网/计费） | 仅在线联调 DSH headless planner；解析与回退逻辑均在 `[ENV: CPU-TORCH]` 下用 mock 覆盖。 |

### 2.3 阶段依赖与关键耦合警示

> **关键耦合警示（先改哈希，再删文件）**  
> `src/research/run.py:82-84` 对 `src/**/*.py` 做全量哈希并写入 `protocol["source_sha256"]`。如果在改造 `source_sha256` 范围之前直接删除 `src/loss/utils.py`、`src/models/moe_model.py`、`src/models/mamba.py`、`src/models/utils_*.py` 或 `src/tools/save_checkpoint.py`，会立即导致既有 `memory.sqlite3` 中历史 `scope` ID 发生漂移（无法原位续跑，只能通过 `--recall-scope` 迁移引用）。因此必须先完成 **`P0-04`**（明确协议指纹边界与 schema 迁移策略），再执行 **`P0-05`**（清理坏/空文件）。

```mermaid
flowchart TD
    P0A["Phase 0: 跨平台兼容与环境基线 (P0-01 ~ P0-03)"]
    P0B["Phase 0: 协议指纹解耦与坏文件清理 (P0-04 -> P0-05)"]
    P1["Phase 1: 核心逻辑与校验漏洞修复 (P0-06 ~ P0-10)"]
    P2["Phase 2: 口径统一、进程清理与记忆恢复 (P1-01 ~ P1-05)"]
    P3["Phase 3: KV Cache、训练通用化、外部解耦与 CI (P2-01 ~ P2-04)"]
    P4["Phase 4: 四轨契约统一与研究框架演进 (P2-05, P3-01 ~ P3-02)"]
    P5["Phase 5: OPD 蒸馏链路实现 (P3-03)"]

    P0A --> P1
    P0B --> P1
    P1 --> P2
    P2 --> P3
    P3 --> P4
    P3 --> P5
    P4 --> P5
```

---

## 3. 总执行看板（Master Checklist）

> **实施与独立验收状态（2026-12-13，基线 `368c3ca6`）**：全部 23 项代码改造与本地自动化测试已落地并通过独立审查者全量回归（Python 3.10.22 + `torch 2.14.1`：`84/84 OK`；Python 3.9.6 纯标准库 `test_external_train.py`：`12/12 OK`；`test_contracts.py` 连续 10 轮压测 `10/10` 零偶发；25/25 `src/` 模块全量可导入；零 0 字节文件/空目录）。其中 12 项纯本地项已完全闭环，其余 11 项已完成代码实现与本地 CPU/Mock 独立验收，仍需在对应目标环境（A800 GPU / Bridge+verl GPU / 在线 DSH / GitHub Actions 远端 Runner）补做实机联调验收，已在条目末尾显式标注。

- [x] **P0-01** 修复 macOS 软链路径导致的单测失败（`tests/test_external_train.py`、`tests/test_megatron_patch.py`） `[ENV: CPU-STD / CPU-TORCH]` — 本地独立验收通过
- [x] **P0-02** 消除 `scripts/a800_smoke.sh` 对 GNU `realpath -m` 的硬依赖 `[ENV: CPU-STD / A800-PATCH]` — 本地 CPU/macOS 验收通过；待 A800 补验真机 `all/rollout`
- [x] **P0-03** 声明 Python >= 3.10（方案 B）、补齐 `numpy` 与分层依赖（`pyproject.toml`、`requirements.txt`、`src/utils.py`） `[ENV: CPU-STD / CPU-TORCH]` — 本地独立验收通过
- [x] **P0-04** 收窄 `src/research/run.py` 的 `source_sha256` 范围并移除非实验参数耦合（**前置依赖：必须在 P0-05 前执行**） `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P0-05** 清理坏代码、伪 MoE 副本与占位空文件/空目录（依赖 `P0-04`） `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P0-06** 修复 `src/rsi/evaluate.py` 的 `FINAL` 缩进误判、`too_long`/`no_eos` 优先级倒置与 CUDA RNG 未隔离 `[ENV: CPU-TORCH / A800-PATCH]` — 本地 CPU 验收通过；待 CUDA GPU 补验 RNG 恢复
- [x] **P0-07** 对齐 Torch 与 Megatron-Patch 采样词表掩码（屏蔽 `PAD`/`UNK`） `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P0-08** 补齐 `src/rsi/run_round.py` 完整配置校验、延后创建输出目录并修复 `src/rsi/data.py` 边界 Bug `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P0-09** 修复 AutoResearch `--min-gain 0` 语义冲突与 `run_trial` 参数透传遗漏 `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P0-10** 加固 `scripts/external_train.py` 的 HF 校验、异常处理与 `verl-grpo` 产物校验 `[ENV: CPU-STD / GPU-BRIDGE-VERL]` — 本地契约验收通过；待 Bridge/verl GPU 实机补验
- [x] **P1-01** 统一 Torch 与 Patch 的 SFT Loss 聚合口径并将验证集改为确定性无放回评估 `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P1-02** 加固 Pai-Megatron-Patch 进程组清理、超时保护、日志匹配与指标采集 `[ENV: CPU-TORCH / A800-PATCH]` — 本地 Mock/真实进程组验收通过；待 A800 补验实机日志与指标
- [x] **P1-03** 为 AutoResearch 增加 `SIGTERM` 清理、僵死 `running` 回收与失败重试能力 `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P1-04** 为 AutoResearch 补齐逐题 Paired Bootstrap 检验与同 seed 前缀计算复用 `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P1-05** 增强 RSI 可观测性（保留 Torch 原始样本）、模型复用、输出隔离与 DSH Planner 容错（已按实测 `dsh v0.2` 修正 `--profile headless` + `DSH_PERMISSION_MODE=read-only` 调用协议） `[ENV: CPU-TORCH / EXTERNAL-DSH]` — 本地 CPU/CLI 协议验收通过；待配置 `DEEPSEEK_API_KEY` 在线联调
- [x] **P2-01** 为 `DenseGPT` 与 `MegatronGenerator` 增加 KV Cache、EOS 早停与长驻/低开销采样（已适配 `megatron.core.InferenceParams` 原生对象接口与属性回退） `[ENV: CPU-TORCH / A800-PATCH]` — 本地 CPU/Mock 验收通过；待 A800 实机压测
- [x] **P2-02** 解除 `src/train.py` 与 `src/megatron_patch_backend.py` 的硬编码限制（设备/线程/模型/续训/融合算子） `[ENV: CPU-TORCH / A800-PATCH]` — 本地 CPU 验收通过；待 GPU 补验 CUDA/MPS 与 `flash`/`fused`
- [x] **P2-03** 解耦 `scripts/external_train.py` 模型与超参硬编码，补齐 `--seed`、离线本地权重与指标解析 `[ENV: CPU-STD / GPU-BRIDGE-VERL]` — 本地契约验收通过；待 Bridge/verl GPU 实机补验
- [x] **P2-04** 补齐自动化回归测试与 GitHub Actions CI 门禁（Linux + macOS） `[ENV: CPU-TORCH]` — 本地门禁全绿；待推送后由 GitHub Actions 远端 Runner 补验
- [x] **P2-05** 统一四套训练轨道的配置、指标、日志与 Checkpoint 元数据契约 `[ENV: CPU-TORCH]` — 本地独立验收通过（含五轨端到端 `validate_run_summary` 与 10/10 进程组压测）
- [x] **P3-01** 扩展 RSI Verifier 插件、多参数 Planner 与多 Scope / 多后端 AutoResearch `[ENV: CPU-TORCH / A800-PATCH]` — 本地 CPU 验收通过；待 A800 补验 Patch 后端研究运行
- [x] **P3-02** 明确 `src/models/` 架构注册与真正的 Sparse MoE 模型（`src/models/moe_model.py`、`src/models/registry.py`、`src/train.py --arch moe`） `[ENV: CPU-TORCH]` — 本地独立验收通过
- [x] **P3-03** 设计并实现 OPD（On-Policy Distillation）训练与验收闭环（`src/opd/` + `scripts/external_train.py verl-opd`） `[ENV: CPU-TORCH / GPU-BRIDGE-VERL]` — 本地 CPU OPD 与 `verl-opd` 契约验收通过；待 GPU 实机补验

---

## 4. 分期详细改造清单

### Phase 0（P0）：跨平台兼容、环境声明与仓库清理

#### P0-01 修复 macOS 软链路径导致的单测失败
- **环境边界**：`[ENV: CPU-STD]`（`test_external_train.py`） / `[ENV: CPU-TORCH]`（`test_megatron_patch.py`）
- **涉及路径/符号/行号**：
  - `tests/test_external_train.py:41`（`test_checkpoint_handoff_and_completed_run_contract`，连带 `L29, L92, L105`），对应 `scripts/external_train.py:48-50`
  - `tests/test_megatron_patch.py:40-51`（`fake_checkpoint`）、`L64`、`L86, L96, L100`（`test_rollout_smoke_runs_one_sample_without_requiring_correct_answer`）、`L121, L134-137`（`test_dp2_prepare_checks_parent_and_launch_paths`）、`L145`、`L178, L190`（`test_rollout_load_is_pinned_and_tracker_drift_fails_before_launch`）、`L218, L226, L234`（`test_rsi_promotes_patch_candidate_with_pinned_parent_and_missing_token_metric`），对应 `src/train.py:160-162` 与 `src/rsi/megatron_rollout.py:42`
- **现状与根因**：
  - macOS 的 `tempfile.TemporaryDirectory()` 返回 `/var/folders/...`，而被测代码均调用了 `Path.resolve()` 将其规范化为 `/private/var/folders/...`。
  - 测试中用未 resolve 的 `Path(tmp)` / `Path(directory)` 与被测代码返回的 resolved 路径做 `==` 或字符串比对，导致 `test_external_train.py:66` 与 `test_megatron_patch.py:137` 实测直接 `FAIL`；且在 Python 3.11+ 下 `test_megatron_patch.py` 的 `L96/L100`、`L190`、`L226/L234`（其中 `L234` `checkpoint.root != parent` 在 macOS 上会恒为 `True`，静默破坏断言语义）同样受影响。
- **改造方案**：
  1. 在 `tests/test_external_train.py` 所有 `tempfile.TemporaryDirectory()` 用例中统一使用 `Path(tmp).resolve()`。
  2. 在 `tests/test_megatron_patch.py` 所有用例和 `fake_checkpoint(run, iteration)` 入口统一对 `run` / `directory` 执行 `.resolve()`，消除 `/var` 与 `/private/var` 混用。
  3. 检查其余测试文件（`test_training.py`、`test_rsi.py`、`test_research.py`），确保临时根目录也统一规范化。
- **前置依赖与风险**：无前置依赖；风险极低，不改变任何生产代码契约。
- **验收标准与验证命令**：
  - **基线可复现命令**（当前在 macOS 下会失败）：
    ```bash
    python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v
    ```
  - **改造后目标验收命令**（macOS 与 Linux 均全部 `OK`）：
    ```bash
    python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v
    # 需 Python 3.11+ 且安装 torch>=2.6（可放在 P0-03 后全量跑）
    python -B -m unittest discover -s tests -p 'test_megatron_patch.py' -v
    ```

#### P0-02 消除 `scripts/a800_smoke.sh` 对 GNU `realpath -m` 的硬依赖
- **环境边界**：`[ENV: CPU-STD]`（语法与路径解析验证） / `[ENV: A800-PATCH]`（GPU 端到端 smoke）
- **涉及路径/符号/行号**：
  - `scripts/a800_smoke.sh:15, 19-20`（`realpath "$4"`、`realpath "$1"`、`realpath -m "$2"`）
- **现状与根因**：
  - 第 20 行 `output="$(realpath -m "$2")"` 使用 GNU coreutils 专有参数 `-m`，在 macOS（BSD `realpath`）上直接报 `realpath: illegal option -- m` 退出，导致 `README.md:53` 标明可在 CPU 运行的 `prepare` 模式在 macOS 开发机上无法启动。
- **改造方案**：
  1. 在 `scripts/a800_smoke.sh` 中抽出纯 Python 跨平台路径解析辅助函数（复用已有的 `python_bin="${PYTHON_BIN:-python}"`，并将其定义前移到路径解析之前），例如 `abs_path() { "$python_bin" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve(strict=False))' "$1"; }`；对必须存在的 `patch_root` 和 `checkpoint` 用 `strict=True`。
  2. 为 `scripts/a800_smoke.sh` 补充 `bash -n` 静态语法检查及 CPU `prepare` 路径解析测试（mock `patch_root`）。
- **前置依赖与风险**：无前置依赖；需保证在 Linux（A800 容器）与 macOS 上解析不存在的输出目录路径均返回绝对路径。
- **验收标准与验证命令**：
  - **基线可复现命令**（在 macOS 下可复现 `illegal option -- m`）：
    ```bash
    realpath -m /tmp/nano-smoke-nonexistent-dir
    ```
  - **改造后目标验收命令**：
    ```bash
    bash -n scripts/a800_smoke.sh
    # 改造后使用 mock patch_root 在 macOS/Linux 上均可无报错进入 prepare 流程（需 Python 3.11+ & torch）
    PYTHON_BIN=python bash scripts/a800_smoke.sh <fake_or_real_patch_root> /tmp/nano-smoke-prepare-check prepare
    ```

#### P0-03 补齐 Python >= 3.11 版本声明、`numpy` 依赖与项目打包元数据
- **环境边界**：`[ENV: CPU-STD]` / `[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `requirements.txt:1`（仅含 `torch>=2.6`）
  - `src/megatron_patch_backend.py:119`（`import numpy as np`）
  - `src/rsi/megatron_rollout.py:66`、`src/rsi/run_round.py:185`、`src/research/run.py:21`（均调用 Python 3.11+ `hashlib.file_digest`）
  - `src/rsi/evaluate.py:87`（Python 3.10+ `zip(..., strict=True)`）
  - 新增：`pyproject.toml`、`src/__init__.py`、`src/models/__init__.py`
- **现状与根因**：
  - `README.md:83` 仅在 RSI 章节口头提到需要 Python 3.11+，但无 `pyproject.toml` 声明 `requires-python = ">=3.11"`，也无运行期提示；实测在 Python 3.10.22 下 7 个测试直接抛 `AttributeError: module 'hashlib' has no attribute 'file_digest'`。
  - `src/megatron_patch_backend.py:119` 运行期导入 `numpy`，但 `requirements.txt` 未声明，极简容器环境执行 `write_indexed_data` 会报 `ModuleNotFoundError`。
- **改造方案**：
  1. 新增 `pyproject.toml`，显式声明 `requires-python = ">=3.11"`，核心依赖包含 `torch>=2.6`、`numpy>=1.26`（或在 `[project.optional-dependencies]` 中区分 `dev`、`patch`、`bridge`、`verl` 的环境说明），同步更新 `requirements.txt` 补齐 `numpy`。
  2. 决策并固定 Python 版本策略（二选一，**推荐方案 A**）：
     - **方案 A（推荐）**：锁定 Python `>=3.11`（与 `README.md:83` 一致），并在 CLI 顶层或打包元数据中尽早给出明确版本报错；
     - **方案 B（备选，若目标 A800/PAI 镜像仍为 Python 3.10）**：抽一个 5 行分块 `file_sha256` 辅助函数替代 3 处 `hashlib.file_digest`，并将 `requires-python` 放宽至 `>=3.10`。
  3. 补齐 `src/__init__.py`、`src/models/__init__.py` 等显式包标识（同步关注 `P0-04` 对源码哈希的影响）。
- **前置依赖与风险**：若选方案 B 需同步调整 `README.md:83` 版本说明；新增 `src/__init__.py` 会触发 `src/research/run.py:82-84` 源码哈希变更，建议与 `P0-04` 统筹提交。
- **验收标准与验证命令**：
  - **基线可复现命令**（查看当前依赖缺失）：
    ```bash
    cat requirements.txt && grep -rn "file_digest\|import numpy" src/
    ```
  - **改造后目标验收命令**：
    ```bash
    python -B -c "import tomllib, pathlib; cfg=tomllib.loads(pathlib.Path('pyproject.toml').read_text()); print(cfg['project']['requires-python'], cfg['project']['dependencies'])"
    python -B -c "import torch, numpy; print(torch.__version__, numpy.__version__)"
    ```

#### P0-04 收窄 AutoResearch 协议指纹范围并剥离非实验参数耦合
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/research/run.py:77-98`（`protocol_for`）
  - `src/research/run.py:82-84`（`source_sha256` 扫描整个 `src.rglob("*.py")` 且使用 `str(p.relative_to(src))`）
  - `src/research/run.py:91-97`（`config` 包含 `timeout_per_trial`、`min_gain`、`max_regression`）
  - `src/research/memory.py:134-138`（`scope_findings`）
- **现状与根因**：
  1. `source_sha256` 对整个 `src/**/*.py` 哈希，导致修改/删除毫不相干的 `src/loss/utils.py`、`src/models/moe_model.py`、`src/megatron_patch_backend.py` 甚至空文件都会让所有历史 AutoResearch `scope` 失效。
  2. `str(p.relative_to(src))` 未使用 `.as_posix()`，跨平台路径分隔符不一致。
  3. `timeout_per_trial`（纯运维超时保护）以及 `min_gain`/`max_regression`（事后判定阈值，不影响采样与训练产物）被编入 `protocol["config"]`，调大超时或调整复核门槛都会被迫开新协议、丢弃已跑完的昂贵 trial。
- **改造方案**：
  1. 将 `source_sha256` 改为仅哈希当前 study 实际执行路径白名单文件（如 Torch RSI study 仅包含 `experiment_data.py`、`models/dense_model.py`、`train.py`、`rsi/data.py`、`rsi/evaluate.py`、`rsi/run_round.py`），并统一使用 `.as_posix()` 排序。
  2. 将 `timeout_per_trial` 移出 `protocol["config"]`（仅记录在单次 `plan.json` 运行元数据中）。
  3. 将 `min_gain`/`max_regression` 从决定 trial 生成过程的 `protocol` 中拆分为**默认判定阈值**或仅在 `comparisons()`/`--inspect-scope` 时传入（需同步处理 `scope_findings` 与 `recall`：将协议 `schema` 从 `1` 升级为 `2`，或保留对 `schema==1` 历史 SQLite 记录的只读查看与迁移提示）。
  4. **历史记忆兼容说明**：在变更说明中明确告知，协议字段调整会开启新 `scope`，已有 `schema=1` 工作区仍可通过 `--list-scopes` / `--inspect-scope` 查看历史证据。
- **前置依赖与风险**：**必须在 `P0-05` 之前执行**，避免清理无关文件引起二次 `scope` 漂移；需同步更新 `tests/test_research.py` 中涉及 `scope_findings` 和 `changed_fields` 的断言。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    1. 修改或删除 `src/models/mamba.py` 等非白名单文件前后，`protocol_for(args)["source_sha256"]` 保持不变。
    2. 改变 `--timeout-per-trial` 前后，`fingerprint(protocol_for(args))` 保持不变。
    3. `python -B -m unittest discover -s tests -p 'test_research.py' -v` 全量通过（含新增指纹稳定性单测与旧 `schema=1` 兼容读取单测）。

#### P0-05 清理坏代码、伪 MoE 副本与占位空文件/空目录
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - 坏代码：`src/loss/utils.py:1-10`（L3 `from torch.nn import Functional as F` 拼写错误；L5-10 空函数 `cross_entropy_loss`）
  - 伪 MoE 重复实现：`src/models/moe_model.py:1-333`（内容为旧版稠密 `GPT`，无 MoE 逻辑）
  - 占位/空文件：`src/models/mamba.py:1-4`、`src/models/utils_attention.py`（0B）、`src/models/utils_ffn.py`（0B）、`src/models/utils_mtp.py`（0B）、`src/debug.ipynb`（0B）、未跟踪文件 `src/tools/save_checkpoint.py`（0B，实施时由维护者确认删除）
  - 空目录：`src/data/`、`src/optimizer/`
- **现状与根因**：
  - 上述文件在全仓库中零引用（已通过 `grep` 核实），但极易误导贡献者与静态分析工具（`src/loss/utils.py` 一导入即 `ImportError`，`src/models/moe_model.py` 名不副实且制造 333 行重复代码）。
- **改造方案**：
  1. 在 `P0-04` 落地后，移除未使用的坏/空占位文件与空目录（`src/loss/utils.py`、`src/models/moe_model.py`、`src/models/mamba.py`、`src/models/utils_*.py`、`src/debug.ipynb`、`src/data/`、`src/optimizer/` 及未跟踪的 `src/tools/save_checkpoint.py`）。
  2. 若短期确有规划保留 `loss` 或 `models` 扩展点，以 `docs/` 设计文档替代空文件；真实 MoE/Mamba 待 `P3-02` 按需立项实现。
- **前置依赖与风险**：强依赖 **`P0-04`**（避免触发无意义的 `source_sha256` 历史 `scope` 失效）。
- **验收标准与验证命令**：
  - **基线可复现命令**（确认当前存在 0 字节文件与损坏导入）：
    ```bash
    find src -type f -size 0 | sort
    grep -n "Functional" src/loss/utils.py
    # 在安装了 torch 的环境中执行会直接触发 ImportError：
    # python -B -c "import src.loss.utils"
    ```
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`，确认无 0 字节文件且 `src/` 下所有 `.py` 模块均可正常编译和导入）：
    ```bash
    test -z "$(find src -type f -size 0)"
    python -B -m compileall -q src scripts tests
    python -B -c "import importlib, pathlib; [importlib.import_module('.'.join(p.with_suffix('').parts)) for p in sorted(pathlib.Path('src').rglob('*.py')) if p.name != '__init__.py']"
    ```

---

### Phase 1（P0）：核心正确性 Bug 与契约漏洞修复

#### P0-06 修复 RSI 验证器、状态判定优先级与 CUDA RNG 隔离缺陷
- **环境边界**：`[ENV: CPU-TORCH]`（CPU 逻辑单测） / `[ENV: A800-PATCH]`（CUDA RNG 实测验证）
- **涉及路径/符号/行号**：
  - `src/rsi/evaluate.py:21-22`（`verify`：`FINAL.fullmatch(text.splitlines()[-1])`）
  - `src/rsi/evaluate.py:32, 37`（`sample`：`torch.random.fork_rng(devices=[])`；`inputs = torch.tensor([prefix])` 硬编码 CPU）
  - `src/rsi/evaluate.py:50-56`（`sample`：`too_long` 与 `reserved_token` 位于 `verify(..., ended)` 之前）
- **现状与根因**：
  1. `verify()` 对整体 `response.strip()` 后直接对 `text.splitlines()[-1]` 做 `FINAL.fullmatch`，若多行回答最后一行带有前导缩进（如 `"step 1\n  Final: 5"`），会被误判为 `unparseable`。
  2. `sample()` 在检查 `ended` 之前先判断 `len(prefix) + len(byte_tokens(normalized)) + 1 > args.seq_len`（L53-54）。当 prompt 恰好位于 `load_splits`（`src/rsi/data.py:51`）允许的边界 `len(prefix) + max_new_tokens == args.seq_len` 且生成满额未产出 `EOS` 时，会被错误标记为 `"too_long"` 而非 `"no_eos"`。
  3. `fork_rng(devices=[])` 仅保护 CPU RNG，未隔离 CUDA RNG；当 `src/rsi/megatron_rollout.py:187` 在 GPU 上调用 `sample()` 时，L35 的 `torch.manual_seed(...)` 会永久修改调用方 CUDA RNG 状态。此外 L37 未按模型所在设备放置 `inputs`。
- **改造方案**：
  1. `src/rsi/evaluate.py:22` 改为 `FINAL.fullmatch(text.splitlines()[-1].strip())`。
  2. 明确 `sample()` 的错误分类优先级：`invalid_bytes` -> `no_eos`（`if not ended` 优先判定） -> `reserved_token` -> `too_long` -> `verify(response, answer, ended=True)`。
  3. 动态确定待隔离设备列表：当 `torch.cuda.is_available()` 时传入当前 CUDA 设备（如 `devices=[torch.cuda.current_device()]`，否则 `devices=[]`），并确保在 GPU 模型下 `inputs` 放置在模型设备（或由 generator 内部统一处理并明确契约）。
- **前置依赖与风险**：需核对现有单测与日志消费方是否依赖 `too_long` vs `no_eos` 统计分布。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`，需在 `tests/test_rsi.py` 新增对应单测）：
    - `verify("Reason\n  Final: -5", -5)` 返回 `"correct"`；
    - 边界构造 `len(prefix) + max_new_tokens == seq_len` 且未生成 `EOS` 时返回 `"no_eos"` 而非 `"too_long"`；
    - `python -B -m unittest discover -s tests -p 'test_rsi.py' -v` 全绿。
  - **CUDA RNG 隔离验证**（`[ENV: A800-PATCH]` 或任意单卡 CUDA 环境）：在 `sample()` 前后记录 `torch.cuda.get_rng_state()`，验证退出后完全恢复一致。

#### P0-07 对齐 Torch 与 Megatron-Patch 采样词表掩码（屏蔽 `PAD`/`UNK`）
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/models/dense_model.py:279-310`（`DenseGPT.generate`）
  - `src/rsi/evaluate.py:38-40`（调用 `model.generate`）
  - 参照实现：`src/rsi/megatron_rollout.py:138`（`logits = logits[:, :EOS + 1] / temperature`）与 `src/experiment_data.py:7-10`（`EOS = 256, PAD = 257, UNK = 258, VOCAB_SIZE = 259`）
- **现状与根因**：
  - `MegatronGenerator.generate` 显式截断/屏蔽了 `> EOS` 的无效 token（`PAD`、`UNK` 及 padded vocab），仅在 `[0..255, EOS]` 上采样。
  - `DenseGPT.generate` 未屏蔽 `PAD` (257) 和 `UNK` (258)，导致 Torch 后端采样概率浪费在无效控制 token 上，随后在 `src/rsi/evaluate.py:46-48` 被 `bytes(tokens)` 抛出 `ValueError` 并记为 `invalid_bytes`，造成两后端采样语义不一致。
- **改造方案**：
  1. 在 `DenseGPT.generate` 增加可选参数 `max_token_id: Optional[int] = None`（或 `forbidden_token_ids`），在 `top_k` 和 `softmax` 前将不允许的 token logits 置为 `-inf`（或切片至 `max_token_id + 1`）。
  2. 在 `src/rsi/evaluate.py:38-40` 统一传入 `max_token_id=EOS`（同时保持 `MegatronGenerator.generate` 签名兼容），确保两端采样词表空间严格一致。
- **前置依赖与风险**：改变 Torch 采样分布会影响 `--demo` 在固定 seed 下的精确数字复现（例如 `README.md:92` 与 `tests/test_rsi.py:71-91` 的 `test_actual_sft_recursive_checkpoint`）；实施时须实测验证该回归测试，如数值边界有微小波动需评估并同步更新注释/预期。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 新增单测：构造权重使 `PAD`/`UNK` logits 极大，调用 `DenseGPT.generate(..., max_token_id=EOS)` 断言输出 token 全部 `<= EOS`；
    - `python -B -m unittest discover -s tests -p 'test_rsi.py' -v` 与 `test_training.py` 通过。

#### P0-08 修复 RSI 启动校验缺失、提前创建目录与 `select_sft` 边界 Bug
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/rsi/run_round.py:148-162`（在 `load_splits` 和预算检查之前执行 `root.mkdir`）
  - `src/rsi/run_round.py:181-183`（仅检查 `model.config.max_seq_len != args.seq_len`，未校验完整 `DenseGPTConfig`，对比 `src/train.py:52-63`）
  - `src/rsi/data.py:30`（`json.loads(line)` 未包装 `location`）、`L71-79`（`correct[row["id"]]` 未防未知 id）
  - `src/rsi/data.py:83-86, 111`（`successes[qid] == attempts[qid]` 在 `attempts == 0` 时为 `True`）
  - `src/rsi/data.py:100-107`（replay 仅单遍遍历，无法在 `replay` 池较小时达到目标 `target_replay_tokens`）
- **现状与根因**：
  1. 用户传入层数/隐藏维/词表与 `src/train.py` 默认结构不匹配的 Torch checkpoint 时，`run_round` 会在跑完昂贵的初始 dev 与首轮 rollout 后才在 `fit()` 崩溃。
  2. `--data-dir` 非法或预算不足时，`root.mkdir` 已提前留下空目录（违背 `src/train.py:176-183` 的先校验后建目录约定）。
  3. `select_sft` 在某题 `attempts == 0` 时将其误计入 `always_correct_prompts`。
  4. `select_sft` 对 `replay` 仅单遍遍历：当 `fresh_tokens` 大且 `replay_fraction` 高（如 `0.5`）时，若 `replay` 集总 token 不足 `target_replay_tokens`，多个不同 `replay_fraction` 都会被截断到同一上限，进而在 `src/research/memory.py:100-101` 被判定 `same_actual_replay` 而排除对照。
- **改造方案**：
  1. 将 `src/train.py:52-59` 的默认 `DenseGPTConfig` 构造提取为公共函数 `default_torch_config(seq_len)`（后续与 `P2-02` 衔接），并在 `src/rsi/run_round.py:181-183` 校验完整 `model.config == expected_config`。
  2. 将 `root.mkdir(parents=True, exist_ok=False)` 移至参数、输入 split（非 demo 模式下）与预算校验之后。
  3. `src/rsi/data.py:85, 111` 改为 `attempts[qid] > 0 and successes[qid] == attempts[qid]`；`L30` 捕获 `json.JSONDecodeError` 包装 `{path}:{number}`；`L71-79` 显式校验 `row["id"] in correct`。
  4. `src/rsi/data.py:100-107` 支持确定性循环过采样（带轮次偏移和上限保护，避免单条 replay 超过 `target_replay_tokens` 死循环），并在 `stats` 中记录 `replay_cycles` / `replay_capped` 标记。
- **前置依赖与风险**：循环填充 replay 会让高比例 `replay_fraction` 实际包含重复样本，需在 `stats` 中透明披露以便实验归因。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`，补充 `tests/test_rsi.py` 单测）：
    - 传入 `num_layers=3` 的 Torch checkpoint 给 `src.rsi.run_round` 时在初始评估前即报错返回非 0；
    - 预算不足时输出目录不被创建；
    - `select_sft` 在存在未采样题目（`attempts == 0`）时 `always_correct_prompts == 0`；
    - `select_sft` 在 `target_replay_tokens` 大于单遍 `replay` 总 token 时仍能逼近目标 `actual_replay_fraction`；
    - `python -B -m unittest discover -s tests -p 'test_rsi.py' -v` 全绿。

#### P0-09 修复 AutoResearch `--min-gain 0` 语义冲突与 `run_trial` 参数透传遗漏
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/research/memory.py:107-110`（`comparisons`：`pair["delta"] >= min_gain and pair["delta"] > 0`）
  - `src/research/run.py:72`（允许 `0 <= args.min_gain <= 1`）
  - `src/research/run.py:101-110`（`run_trial` 构造 `src.rsi.run_round` 命令，未传 `--min-gain` 与 `--max-regression`）
- **现状与根因**：
  1. CLI 允许 `--min-gain 0`，但 `comparisons` 硬加了 `and pair["delta"] > 0`，导致 `--min-gain 0` 且 `delta == 0` 时被判不通过，与 CLI 契约及 `src/rsi/evaluate.py:107` 的 `gain >= min_gain` 不一致。
  2. `run_trial` 漏传 `--min-gain` 和 `--max-regression` 给 `src.rsi.run_round`，当用户自定义阈值运行研究搜索时，底层 RSI 仍按默认 `0.02/0.02` 写入 `decision.json["promoted"]`，造成 `evidence["promoted"]` 与外层 `clears_gate` 口径割裂。
- **改造方案**：
  1. 明确 `--min-gain` 语义：若允许 `0` 表示非负门槛，则改为 `pair["delta"] >= min_gain`（显著性由 `P1-04` 引入的 paired bootstrap CI 负责，或将 `--min-gain` 约束与文档口径完全统一；推荐前者并与 `src/rsi/evaluate.py:107` 保持一致）。
  2. 在 `src/research/run.py:101-110` 的 `command` 中补齐 `"--min-gain", str(args.min_gain), "--max-regression", str(args.max_regression)`。
- **前置依赖与风险**：需配合 `P0-04`（将 `min_gain`/`max_regression` 从 trial 生成协议哈希中剥离时，注意底层 `decision.json["promoted"]` 仅代表运行时的默认参考，最终比较结论以 `comparisons()` 按查询阈值重算为准）。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`，补充 `tests/test_research.py` 单测）：
    - `comparisons(..., min_gain=0.0, max_regression=0.02)` 在 `delta == 0.0` 且无题族回退时行为符合约定；
    - mock `subprocess.run` 断言 `run_trial` 传给 `src.rsi.run_round` 的 argv 包含 `--min-gain` 与 `--max-regression`；
    - `python -B -m unittest discover -s tests -p 'test_research.py' -v` 全绿。

#### P0-10 加固 `scripts/external_train.py` 的 HF 校验、异常处理与 `verl-grpo` 产物校验
- **环境边界**：`[ENV: CPU-STD]`（契约单测） / `[ENV: GPU-BRIDGE-VERL]`（真实链路验收）
- **涉及路径/符号/行号**：
  - `scripts/external_train.py:119-138`（`check_hf_model`：L122-124 仅 `.is_file()` 未查非空；L131-137 畸形 `index.json` 抛 `TypeError`/`AttributeError` 且未校验 shard 相对路径安全）
  - `scripts/external_train.py:169, 172, 182`（未显式传 `encoding="utf-8"`）
  - `scripts/external_train.py:180-182`（`verl-grpo` 仅检查 `actor/model_world_size_*.pt`，未校验 `README.md:221` 承诺的 `rollouts/`、`validation/` 和 reward 日志）
  - `scripts/external_train.py:183`（`except` 未覆盖异常或校验未统一转为 `ValueError`）
- **现状与根因**：
  1. `tokenizer.json` / `tokenizer.model` / `spiece.model` 为 0 字节空文件时被直接放行。
  2. `model.safetensors.index.json` 为 `[]`/`null` 或 `weight_map` 非 dict、值为非字符串时抛出 `TypeError`/`AttributeError`，绕过 `L183` 的 `except` 导致未捕获 traceback 崩溃；若 `weight_map` 含 `../` 路径还存在路径越界读取风险。
  3. `verl-grpo` 即使未产出任何 `rollouts/`、`validation/` 文件或日志中无 reward 记录，也会写入 `summary.json` 标记 `completed`，违背 `README.md:221` 契约。
- **改造方案**：
  1. `check_hf_model` 对存在的 `tokenizer.json`/`tokenizer.model`/`spiece.model` 强制调用 `require_file()`（非空）；至少存在一个非空文件，否则要求 `vocab.json` 与 `merges.txt` 均非空。
  2. 解析 `index.json` 时显式指定 `encoding="utf-8"`，捕获 `(UnicodeError, json.JSONDecodeError)` 并校验顶层为 `dict`、`weight_map` 为非空 `dict`、每个 shard 值为非空字符串且 `(path / shard).resolve().is_relative_to(path.resolve())`，不符合均统一抛出 `ValueError`。
  3. 为 `verl-grpo` 新增 `check_verl_outputs(root, product, gpus, log_path)`：除检查各 rank actor 权重外，校验 `root / "rollouts"` 与 `root / "validation"` 目录均存在且至少包含一个非空产物文件，并校验 `training.log` 含 reward/validation 指标行（同步更新 `tests/test_external_train.py` 的 mock worker 产出相应 fixture）。
  4. 文件读写统一加 `encoding="utf-8"`。
- **前置依赖与风险**：依赖 `P0-01`（先保证 `test_external_train.py` 在 macOS 可稳定运行）；校验 `training.log` 的 reward 模式需兼容 verl v0.7.0 控制台输出格式（如 `critic/rewards/mean` / `val-core/` 等），在 GPU 节点联调时以实测日志为准微调正则。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-STD]`）：
    - 在 `tests/test_external_train.py` 新增用例覆盖：0 字节 `tokenizer.json`、`index.json` 为 `null`/`[]`/`{"weight_map": []}`/`{"weight_map": {"a": "../escape"}}`、缺失 `rollouts/` 或 `validation/` 或日志无 reward；
    - `python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v` 全绿。
  - **目标 GPU 验收**（`[ENV: GPU-BRIDGE-VERL]`）：按 `README.md:246-256` 执行三段 4 步 smoke，确认 `summary.json` 通过全部产物校验。

---

### Phase 2（P1）：口径统一、进程稳健性与实验记忆恢复

#### P1-01 统一 Torch 与 Patch 的 SFT Loss 聚合口径并改为确定性验证
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/train.py:29-46, 71-72`（`torch_sampler` 用 `torch.randint` 有放回抽样，`validation = [valid() for _ in range(args.eval_batches)]`）
  - `src/train.py:74-77`（`loss(batch)` 按每条样本均摊后再对 batch 求均值，对比 `src/megatron_patch_backend.py:193` 的 `--calculate-per-token-loss`）
- **现状与根因**：
  1. Torch 验证集默认只做 `eval_batches=2` 次有放回随机抽样（8 条样本），内置验证集有 24 条却覆盖不全且会抽重，估值方差高且受 `batch_size` 影响。
  2. Torch 的 SFT loss 是 sample-mean（短回复单 token 权重高于长回复），而 Patch 后端显式启用了 `--calculate-per-token-loss`（全 batch 有效 token 总和除以总有效 token 数），两后端优化目标与指标口径不一致。
- **改造方案**：
  1. 新增确定性验证迭代器 `torch_eval_batches(stage, rows, seq_len, batch_size, eval_batches)`：SFT 顺序无放回遍历验证集（当 `--eval-batches` 为 `0` 或 `"all"` 时覆盖全验证集，否则顺序取前 `eval_batches` 个无重复 batch）；Pretrain 按固定步长顺序切窗，确保确定性与覆盖率。
  2. 将 Torch 的 `loss(batch)` 改为与 Patch 一致的 token-level 聚合：`per_token.sum() / labels.ne(IGNORE).sum().clamp_min(1)`（并保留 `--loss-reduction {token,sample}` 可选开关默认 `token`，同步在 `config.json` 与 `summary.json` 记录 `loss_reduction`）。
- **前置依赖与风险**：改变验证抽样与 loss 聚合会微调 `README.md:25-28` 展示的参考 loss 数值，需重跑默认 40 步 CPU 实验并更新 README 参考表（同时注意 `test_training.py:30` 验证的是 `valid_loss < initial_valid_loss`，仍应成立）。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 新增单测构造长短不一的 SFT 样本，断言 `token` 口径 loss 等于所有有效 token 的加权均值，且验证集不出现重复样本；
    - `python -B -m unittest discover -s tests -p 'test_training.py' -v` 全绿；
    - 运行 `python -B -m src.train --stage pretrain --output /tmp/nano-p1-pt` 与 `--stage sft` 验证 loss 收敛。

#### P1-02 加固 Pai-Megatron-Patch 进程组清理、超时保护、日志匹配与指标采集
- **环境边界**：`[ENV: CPU-TORCH]`（mock 单测） / `[ENV: A800-PATCH]`（真实单卡/DP2 验收）
- **涉及路径/符号/行号**：
  - `src/megatron_patch_backend.py:214-223`（`check_warmstart` 精确整行匹配 `line.strip() == loading`）
  - `src/megatron_patch_backend.py:247-281`（`run_patch`：`subprocess.Popen` 无 `start_new_session=True`、无超时、异常时仅 `process.terminate()`）
  - `src/megatron_patch_backend.py:176, 244-294`（跳过 step 0 初始验证；返回字典缺失 `parameters`/`train_token_slots`/`supervised_tokens`/`initial_valid_loss`）
  - `src/megatron_patch_backend.py:116-130`（`sys.path.insert(0, ...)` 修改全局导入路径）
  - `src/rsi/megatron_rollout.py:99-100`（`sample_patch` 无超时与进程组清理）
- **现状与根因**：
  1. 分布式训练子进程出错或被 `Ctrl+C` 中断时，仅 `process.terminate()` 只杀 `torchrun` 父进程，易残留占满 A800 显存的子 rank 进程；且无超时保护，NCCL hang 死会永久卡住。
  2. `check_warmstart` 使用 `line.strip() == loading`，只要日志带时间戳、`[rank0]:` 前缀或 ANSI 颜色码即误报热启失败。
  3. Patch 训练缺少 `initial_valid_loss`、`supervised_tokens`、`train_token_slots`、`parameters` 等关键指标，导致 `README.md:114` 与 `src/rsi/run_round.py:240-242` 不得不将 `supervised_tokens` 置为 `null`，也无法检验训练是否比初始态改善。
- **改造方案**：
  1. 封装统一的 `run_managed_process(argv, env, log_path, timeout, on_line)` 工具：使用 `start_new_session=True`，超时或异常时向整个进程组发送 `SIGTERM`（`os.killpg`），宽限等待（如 10s）后兜底 `SIGKILL`，确保零僵尸进程；在 `run_patch` 与 `sample_patch` 均接入（提供 `--timeout` 参数）。
  2. 将 `check_warmstart` 改为先剥离 ANSI 转义序列，再用锚定关键子串的正则匹配（允许前缀时间戳/rank 标记），同时仍严格校验目标 `root` 路径、`iteration` 与重置到 `iteration 0`。
  3. 指标采集补齐：
     - `train_token_slots` 直接按 `args.steps * args.batch_size * args.seq_len` 计算写入；
     - 解析 Megatron 启动日志中的参数总量写入 `parameters`；
     - 通过在训练前执行 eval（或配置 `--eval-iters` 配合上游 step 0 eval 参数，视 `Megatron-LM-250624` 支持的 flag 实测确认）采集 `initial_valid_loss`；
     - 对 SFT 统计有效 `supervised_tokens`（可基于确定的 cyclic dataloader 步数与 `rows["train"]` token 长度精确推算或解析上游日志，明确标注来源是估算还是日志实测）。
  4. 避免 `write_indexed_data` 在进程内反复污染 `sys.path`（可做去重保护或子进程隔离）。
- **前置依赖与风险**：step 0 eval flag 和参数量日志格式需在真实 `Megatron-LM-250624` 上核实；CPU 环境下先用真实日志样本构建 mock 单测。
- **验收标准与验证命令**：
  - **改造后目标验收命令（本地 CPU mock）**（`[ENV: CPU-TORCH]`）：
    - 在 `tests/test_megatron_patch.py` 新增单测：带 `[rank0]:` / 时间戳 / ANSI 码的 warmstart 日志通过校验；异常中断或超时时进程组及孙进程全部终止；summary 包含 `train_token_slots` 等新增字段；
    - `python -B -m unittest discover -s tests -p 'test_megatron_patch.py' -v` 全绿。
  - **真实 GPU 验收**（`[ENV: A800-PATCH]`）：
    ```bash
    CUDA_VISIBLE_DEVICES=0,1 bash scripts/a800_smoke.sh ../Pai-Megatron-Patch runs/a800-smoke-p1 all
    ```

#### P1-03 为 AutoResearch 增加 `SIGTERM` 清理、僵死 `running` 回收与失败重试能力
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/research/memory.py:22-64`（`_connect` 未启 WAL；`trials` 表无 `started_at`/`updated_at`/`pid`/`attempt` 字段；无回收或重试 API）
  - `src/research/memory.py:158-160`（baseline 状态非 `evaluated` 时永久跳过该 `seed` 全部候选）
  - `src/research/run.py:201-214`（仅捕获 `KeyboardInterrupt`，未处理 `SIGTERM`；`run_trial` 超时无进程组清理）
- **现状与根因**：
  1. 调度器驱逐（`SIGTERM`）、OOM 或断电中断后，SQLite 永久遗留 `status='running'` 行；因 `UNIQUE(scope, seed, ratio)` 约束且无清理命令，该组合永久卡死。
  2. 一旦某个 `seed` 的 `baseline` 因瞬时故障失败或卡在 `running`，`next_trial` L159 直接跳过该 `seed` 下的所有候选 `ratio`，无任何告警或恢复路径。
- **改造方案**：
  1. SQLite 开启 `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=30000;` 提升并发稳健性；在 `trials` 表扩展元数据列（`started_at`、`finished_at`、`worker_pid`、`attempts`，通过 `ALTER TABLE` 向后兼容旧库）。
  2. 在 `src/research/run.py` 注册 `SIGTERM` 信号处理：先终止当前子进程组，再将当前 `running` trial 标记为 `failed`（`error="terminated_by_sigterm"`）后退出。
  3. 在 `Memory` 与 CLI 增加显式运维能力（默认仍保持保守、不静默覆盖）：
     - `--reclaim-stale SECONDS`：将超过阈值且对应 PID 已不存在的 `running` 记录转为 `failed`（`error="reclaimed_stale_running"`）；
     - `--retry-failed`：允许显式重跑 `failed` 状态的 `(scope, seed, ratio)`（保留旧 `artifact` 路径到历史数组，不销毁原始失败现场）；
     - 报告 JSON 中新增 `blocked_seeds` 字段，显式指出因 baseline 处于 `running`/`failed`/`infeasible` 而被跳过的 seed。
- **前置依赖与风险**：需保证旧工作区的 `memory.sqlite3` 自动无损迁移，不破坏 `test_old_running_trial_without_evidence_is_readable`。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`，新增 `tests/test_research.py` 单测）：
    - 向运行中的子进程发送 `SIGTERM`，验证 SQLite 中对应 trial 变为 `failed` 而非遗留 `running`；
    - 构造超时 `running` 和失败 baseline，验证 `--reclaim-stale` 与 `--retry-failed` 能恢复调度并保留失败历史；
    - `python -B -m unittest discover -s tests -p 'test_research.py' -v` 全绿。

#### P1-04 为 AutoResearch 补齐逐题 Paired Bootstrap 检验与同 seed 前缀计算复用
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/research/run.py:138-150`（`run_trial` 未保存 `dev.jsonl` 逐题得分）
  - `src/research/memory.py:78-131`（`comparisons` 仅比较标量 `pass@1` 差值，缺少 candidate vs control 的逐题 paired bootstrap）
  - `src/research/run.py:101-118` 与 `src/rsi/run_round.py:166-217`（同一 `seed` 下 K+1 个 ratio 重复执行 demo bootstrap、初始 dev 评估与 rollout 采样）
- **现状与根因**：
  1. `comparisons` 仅看标量 `delta = b["metrics"]["pass@1"] - a["metrics"]["pass@1"]`，无法判断候选相对 baseline 的增益是否超过随机采样噪声（对比 `src/rsi/evaluate.py:84-122` 已有完整逐题分层 bootstrap）。
  2. 同一 `seed` 跑 1 个 baseline + 3 个候选 ratio 时，会执行 4 次完全相同的 35 步 demo bootstrap、4 次初始 dev 评估和 4 次 rollout 采样，浪费超过 60% 的算力与时间。
- **改造方案**：
  1. **逐题显著性**：在 `run_trial` 的 `proof` 中保存 `dev_scores`（来自 `round_001/dev.jsonl`，保留逐题 `id`/`family`/`correct`/`samples`）；在 `comparisons` 中当双方均含 `dev_scores` 时调用 `src.rsi.evaluate.promotion`（或公共 paired bootstrap 函数）计算 `paired_ci95`、`stable_questions_regressed`、`lost_solvable_questions`、`newly_solvable_questions`，并将其纳入 `clears_gate` 或提供显式 `--require-positive-ci` 门禁（兼容不含 `dev_scores` 的旧记录）。
  2. **同 seed 前缀复用**：为 `src.rsi.run_round` 增加可选只读输入 `--reuse-rollout DIR`（或两阶段支持：缓存 `(scope, seed)` 的 `seed/checkpoint.pt`、`dev_initial.jsonl`、`rollouts.jsonl` 及其 sha256），当命中缓存且哈希校验通过时直接跳过重复的 bootstrap、初始 dev 与 rollout，并严格在 `proof` 中保留相同指纹与原始证据路径（成本统计同时记录 `logical_cost` 与 `cached_cost`，不破坏 `comparisons` 的公平性校验）。
- **前置依赖与风险**：复用缓存必须做强哈希校验（覆盖 seed、数据哈希、初始权重哈希、采样参数），防止缓存污染导致对照失效。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 单测验证：均值略高但单题抖动大、95% CI 跨零的对照被 `paired_ci95` 准确识别；
    - 端到端 CPU 测试：运行 `--demo --ratios 0.1 0.5 --seeds 42 --max-trials 3`，验证第 2、3 个 trial 命中前缀缓存，产出与未缓存路径完全一致的 `initial_model_sha256`、`rollout_sha256` 和 `dev` 指标，且总耗时显著下降；
    - `python -B -m unittest discover -s tests -p 'test_research.py' -v` 全绿。

#### P1-05 增强 RSI 可观测性、模型复用、输出隔离与 DSH Planner 容错
- **环境边界**：`[ENV: CPU-TORCH]`（核心与 mock 单测） / `[ENV: EXTERNAL-DSH]`（在线 DSH 联调）
- **涉及路径/符号/行号**：
  - `src/rsi/run_round.py:101-103`（`fit()` 使用进程全局 `redirect_stdout` / `redirect_stderr`）
  - `src/rsi/run_round.py:119-122`（`sample_checkpoint` 每次从磁盘重载 Torch checkpoint）
  - `src/rsi/run_round.py:125-129`（`score()` 仅写聚合分，丢弃 Torch 原始回复记录）
  - `src/rsi/planner.py:28-47`（`dsh_plan` 仅解析裸 JSON、超时丢失 stdout/stderr、缺少有限数值检查）
- **现状与根因**：
  1. Torch 后端评估 dev/blind 时丢弃了逐样本 `response` 和 `result`（如 `wrong`/`unparseable`/`no_eos`/`invalid_bytes`），难以做错误分析（而 Patch 后端有 `.response.json`）。
  2. 同一次 `run_round` 多次对同一 `origin`/`best` checkpoint 采样，每次都重新 `torch.load`；`fit()` 重定向进程全局标准流非线程安全且对底层输出无效。
  3. DSH 若输出带 ```` ```json ... ``` ```` 代码围栏或前后说明文字，`json.loads(result.stdout)` 直接失败回退；若超时则不写 `dsh.stdout`/`dsh.stderr`，排查困难。
- **改造方案**：
  1. `score()` 同步将原始采样记录写入 `path.with_suffix(".samples.jsonl")`（并在聚合结果或 `decision.json` 中记录错误原因计数分布 `result_counts`）。
  2. 在 `run()` 生命周期内对 Torch 模型加简单内存缓存（按 checkpoint 路径与文件 mtime/sha256 键值缓存，避免重复反序列化）。
  3. 将 `src/train.py` 的输出抽象为可传入 `stream` / `logger` 回调（或通过独立子进程执行训练），去掉 `run_round.py:102` 对全局 `sys.stdout`/`sys.stderr` 的篡改。
  4. `src/rsi/planner.py`：
     - 超时捕获 `TimeoutExpired` 时把 `error.stdout`/`error.stderr` 落盘到 `dsh.stdout`/`dsh.stderr`；
     - 支持从纯 JSON 或单一 ```` ```json ... ``` ```` 代码块中提取 JSON 对象（仍严格拒绝多对象、多余键或越界/非有限值）；
     - 显式检查 `math.isfinite(fraction)` 与 `not isinstance(fraction, bool)`。
- **前置依赖与风险**：新增 `.samples.jsonl` 为增量产物，不影响现有 `dev.jsonl` / `decision.json` 格式兼容性。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 运行 RSI `--demo` 后检查生成了 `dev_initial.samples.jsonl`、`round_001/dev.samples.jsonl`，且 `decision.json` 包含 `result_counts`；
    - 在 `tests/test_rsi.py` 补充 `dsh_plan` 的代码块 JSON、超时部分日志落盘、`NaN`/`bool` 拒绝用例；
    - `python -B -m unittest discover -s tests -p 'test_rsi.py' -v` 全绿。

---

### Phase 3（P2）：推理加速、训练通用化、外部启动器解耦与 CI 门禁

#### P2-01 为 `DenseGPT` 与 `MegatronGenerator` 增加 KV Cache 与 EOS 早停
- **环境边界**：`[ENV: CPU-TORCH]`（`DenseGPT`） / `[ENV: A800-PATCH]`（`MegatronGenerator`）
- **涉及路径/符号/行号**：
  - `src/models/dense_model.py:121-158`（`CausalSelfAttention.forward`）、`L196-200`（`DenseTransformerBlock.forward`）、`L251-276`（`DenseGPT.forward`）、`L278-310`（`DenseGPT.generate` 无 KV Cache、无 EOS 早停、无贪心解码）
  - `src/rsi/megatron_rollout.py:80-110`（每次 `sample_patch` 冷启一次 `torchrun`）与 `L113-146`（`MegatronGenerator.generate` 每步全序列重算无 KV Cache）
- **现状与根因**：
  - `DenseGPT.generate` 与 `MegatronGenerator.generate` 均无 KV Cache，解码步数增大（如 CoT 多行输出 `max_new_tokens=128`）时计算量呈平方级上升；`DenseGPT.generate` 还缺少 `eos_token_id` 早停，所有样本已结束后仍白跑剩余步数。
  - Patch RSI 每轮多次冷启 `torchrun` + `initialize_megatron` + 加载分布式权重，启动开销远超实际小批量推理本身。
- **改造方案**：
  1. 为 `CausalSelfAttention`、`DenseTransformerBlock`、`DenseGPT.forward` 增加可选 `past_key_values` / `use_cache` 接口（保持默认 `use_cache=False` 向下兼容），并在 `DenseGPT.generate` 中实现 prefill + 单 token decode、增量位置索引、`eos_token_id` 批量早停（已结束行补 `eos_token_id`）及 `temperature == 0` 贪心解码；当上下文超过 `max_seq_len` 时自动裁窗回退。
  2. 为 `MegatronGenerator` 评估接入 `Megatron-LM-250624` 原生 `InferenceParams` / KV Cache，并将 `sample_patch` 扩展为支持单次 worker 进程批处理多个 split 请求（或长驻本地 IPC worker）以消除重复冷启开销。
- **前置依赖与风险**：依赖 `P0-07`（先对齐词表掩码）；必须做**数值等价测试**，断言开启 KV Cache 与关闭 KV Cache 在相同 prompt 和随机种子下输出 logits 误差 `< 1e-5` 且生成序列完全一致。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 新增单测验证 `DenseGPT` `use_cache=True` vs `use_cache=False` 的 logits 等价性、`eos_token_id` 提前停止步数、以及 `temperature=0` 确定性贪心输出；
    - 长序列基准脚本对比（如 `seq_len=256, max_new_tokens=64`）确认 KV Cache 显著缩短生成耗时。
  - **目标 GPU 验收**（`[ENV: A800-PATCH]`）：在单卡 A800 运行 `rollout_smoke` 与长回复 rollout 对比吞吐和数值等价性。

#### P2-02 解除 `src/train.py` 与 `src/megatron_patch_backend.py` 的硬编码限制
- **环境边界**：`[ENV: CPU-TORCH]`（Torch 后端） / `[ENV: A800-PATCH]`（Patch 后端）
- **涉及路径/符号/行号**：
  - `src/train.py:50`（写死 `torch.set_num_threads(1)`）、`L52-59`（写死 2 层 128 维 4 头 256 FFN）、`L69`（固定恒定 lr AdamW，无 scheduler）、`L102-105`（未保存 optimizer/scheduler/RNG 状态）、`L144-145`（`--init-from` 禁止用于 `pretrain`）
  - `src/megatron_patch_backend.py:145-158`（模型结构与 `--attention-backend unfused`、`--no-rope-fusion` 等全部硬编码）、`L208-210`（`NVTE_FLASH_ATTN=0`/`NVTE_FUSED_ATTN=0`/`NVTE_UNFUSED_ATTN=1` 锁死）
- **现状与根因**：
  - Torch 训练入口只能跑固定小模型、单线程 CPU、恒定学习率，不支持 GPU/MPS、混合精度、梯度累积与预训练断点续训，扩展真实实验受阻。
  - Patch 后端在 A800 上锁死 unfused attention 和全部关闭融合算子，且无法调节模型维度与层数。
- **改造方案**：
  1. `src/train.py`：
     - 暴露 `--device {auto,cpu,cuda,mps}`、`--num-threads`（默认保持 `1` 以维持确定性基线）、`--amp {none,bf16,fp16}`、`--grad-accum-steps`；
     - 暴露可选模型结构参数（`--num-layers`、`--hidden-size`、`--intermediate-size`、`--num-heads`，默认值保持 `2/128/256/4` 向下兼容）；
     - 暴露 `--lr-schedule {constant,cosine}` 与 `--warmup-steps`；
     - 区分 `--init-from`（仅载权重热启，允许用于 `pretrain` 与 `sft`）与 `--resume-from`（完整恢复 `model` + `optimizer` + `scheduler` + `step` + `rng_state`），并同步更新 `checkpoint.pt` 格式（兼容读取旧版无 optimizer 字段的 checkpoint）。
  2. `src/megatron_patch_backend.py`：
     - 将模型维度参数与 `src/train.py` 共享配置；
     - 增加 `--attention-backend {unfused,fused,flash}` 与 `--enable-fusion` 开关（默认保持当前 `unfused` 以保证兼容与 smoke 稳定，按需在 A800 开启 Flash/Fused Attention）。
- **前置依赖与风险**：依赖 `P1-01`、`P1-02`；`checkpoint.pt` 新增字段时，必须注意 `torch.load(..., weights_only=True)`（`src/train.py:21`）对 optimizer/RNG 状态反序列化的兼容性，确保安全加载。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 单测验证：预训练跑 4 步保存后 `--resume-from` 续跑 4 步，与连续跑 8 步的权重和 loss 严格对齐；
    - 单测验证：自定义 `--num-layers 4 --hidden-size 64 --lr-schedule cosine --grad-accum-steps 2` 正常收敛并被 `src.rsi.run_round` 正确校验加载；
    - `python -B -m unittest discover -s tests -p 'test_training.py' -v` 全绿。
  - **目标 GPU 验收**（`[ENV: A800-PATCH]`）：验证 `--attention-backend flash` / `fused` 在 A800 上正常启动且 loss 有限。

#### P2-03 解耦 `scripts/external_train.py` 硬编码并补齐 `--seed`、离线权重与指标采集
- **环境边界**：`[ENV: CPU-STD]`（CLI/干跑/mock 单测） / `[ENV: GPU-BRIDGE-VERL]`（真实 GPU 验收）
- **涉及路径/符号/行号**：
  - `scripts/external_train.py:10`（硬编码 `QWEN = "Qwen/Qwen3-0.6B"`）
  - `scripts/external_train.py:63-111`（`launch_plan` 硬编码 `qwen3_600m`、`micro_batch_size=1`、`warmup_iters=0`、`split="98,1,1"`、GRPO `lr=1e-6`/`kl_loss_coef=0.001`/`tp=1`/`val_before_train=False`；无 `--seed`）
  - `scripts/external_train.py:170-186`（无超时与进程组清理；`summary.json` 仅写 `status` 与 `artifact`，无 loss/reward/耗时/失败摘要）
- **现状与根因**：
  - 离线 A800 集群无法从 Hugging Face Hub 拉取 `Qwen/Qwen3-0.6B`，但 `bridge-export` 写死了远程 repo ID，无法指向本地参考模型目录。
  - 缺少 `--seed` 与关键训练超参，无法做受控消融；且不解析 Bridge 的 train/valid loss 和 verl 的 reward/val 分数，人工必须翻日志。
- **改造方案**：
  1. 暴露参数（保留现有默认行为完全兼容）：
     - 通用：`--seed`、`--timeout`；
     - `bridge-pretrain`：`--model-recipe`（默认 `qwen3_600m`）、`--micro-batch-size`、`--warmup-iters`、`--split`（默认 `"98,1,1"`）；
     - `bridge-export`：`--hf-model`（默认 `Qwen/Qwen3-0.6B`，支持传入本地已缓存目录路径并校验）；
     - `verl-grpo`：`--lr`、`--kl-coef`、`--micro-batch-size`、`--rollout-tp`、`--val-before-train`。
  2. 复用进程组管理（`start_new_session=True` + 超时强杀进程组）替代裸 `subprocess.run`。
  3. 成功后解析 `training.log` 中的 Bridge loss 摘要 / verl reward 与 validation 摘要写入 `summary.json`（连同 `elapsed_seconds`、输入/产物指纹）；失败时也写入 `summary.json`（`status: "failed"`, `error: ...`, `returncode: ...`）方便上层编排识别（注意更新 `test_failed_or_empty_worker_cannot_report_completion`，确保失败状态绝不被当作 `completed`）。
- **前置依赖与风险**：依赖 `P0-10`；修改失败时是否写 `summary.json` 需与 `tests/test_external_train.py:100`（当前断言失败时不生成 `summary.json`）明确约定——**建议保持失败不写 `summary.json`，改写独立 `error.json` 以 100% 兼容既有契约**。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-STD]`）：
    - `--dry-run` 测试自定义 `--hf-model /local/qwen3`、`--seed 123`、`--lr 5e-7`、`--model-recipe` 正确映射至 argv；
    - mock 日志解析单测验证 `summary.json` 含解析出的 loss / reward 指标，失败时仍不写 `summary.json` 而写 `error.json`；
    - `python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v` 全绿。
  - **目标 GPU 验收**（`[ENV: GPU-BRIDGE-VERL]`）：离线环境下用本地 `--hf-model` 跑通三段 smoke 并核对 `summary.json` 指标。

#### P2-04 补齐自动化回归测试与 GitHub Actions CI 门禁
- **环境边界**：`[ENV: CPU-TORCH]`（CI Runner）
- **涉及路径/符号/行号**：
  - 新增：`.github/workflows/ci.yml`
  - 完善：`tests/test_*.py`
- **现状与根因**：
  - 仓库无 CI 配置，导致 macOS 路径回归、`src/loss/utils.py` 损坏导入、Python 版本漂移等低级故障在合并前未被拦截。
- **改造方案**：
  1. 新增 `.github/workflows/ci.yml`，配置矩阵：
     - OS：`ubuntu-latest` + `macos-latest`；
     - Python：`3.11`、`3.12`；
     - 步骤：安装 `requirements.txt`（CPU Torch wheel）-> `bash -n scripts/a800_smoke.sh` -> `python -B -m compileall src scripts tests` -> `python -B -m unittest discover -s tests -v` -> （可选）ruff 静态检查。
  2. 为所有 P0/P1 修复项补齐单元测试，形成防回归保护网。
- **前置依赖与风险**：依赖 Phase 0 与 Phase 1 全部通过，否则 CI 无法变绿。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 本地执行全套检查命令全部退出码 0：
      ```bash
      bash -n scripts/a800_smoke.sh
      python -B -m compileall -q src scripts tests
      python -B -m unittest discover -s tests -v
      ```
    - GitHub Actions 在 `ubuntu-latest` 与 `macos-latest` 两个平台均全绿。

---

### Phase 4（P2-P3）：四套训练轨道协议统一与研究框架演进

#### P2-05 统一四套训练轨道的元数据、指标与 Checkpoint 契约
- **环境边界**：`[ENV: CPU-TORCH]`（契约校验单测）
- **涉及路径/符号/行号**：
  - 轨道 1：`src/train.py`（Torch `.pt`）
  - 轨道 2：`src/megatron_patch_backend.py`（Patch `torch_dist`）
  - 轨道 3：`src/rsi/run_round.py` & `src/research/run.py`
  - 轨道 4：`scripts/external_train.py`（Bridge / HF / verl）
  - 新增：`src/contracts.py`（或 `src/core/contracts.py`）
- **现状与根因**：
  - 四套轨道各自维护一套 `config.json` / `launch.json` / `summary.json` 字段与子进程封装，`external_train.py` 独立在 `scripts/` 下不共享任何 `src/` 协议，AutoResearch 只能消费单一 Torch RSI 产物。
- **改造方案**：
  1. 在 `src/contracts.py` 定义最小统一数据结构（版本化 `schema_version`）：
     - `CheckpointRef`（`backend`、`format`、`path`、`step`/`iteration`、`sha256`/manifest）；
     - `RunSummary`（`schema_version`、`backend`、`stage`、`status`、`steps`、`metrics`、`tokens`、`checkpoint`、`elapsed_seconds`）；
     - 通用安全子进程运行器（收拢 `megatron_patch_backend.py`、`megatron_rollout.py`、`research/run.py`、`external_train.py` 四处重复的子进程调用与超时/进程组清理代码）。
  2. 保持既有字段向后兼容（仅做增量规范字段与统一校验器）。
- **前置依赖与风险**：依赖 `P1-02`、`P2-03`；注意避免过度抽象，保持单文件易读的轻量化风格。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 新增 `tests/test_contracts.py`，对四套轨道的 `summary.json` / `CheckpointRef` 执行统一 schema 校验全部通过；
    - 全量 `python -B -m unittest discover -s tests -v` 全绿。

#### P3-01 扩展 RSI Verifier 插件、多参数 Planner 与多 Scope / 多后端 AutoResearch
- **环境边界**：`[ENV: CPU-TORCH]` / `[ENV: A800-PATCH]`（Patch 后端验证）
- **涉及路径/符号/行号**：
  - `src/rsi/evaluate.py:14-26`、`src/rsi/data.py:38, 64`（硬编码整数答案验证器）
  - `src/rsi/planner.py:11-47`（仅支持单标量 `replay_fraction`）
  - `src/research/run.py:35, 103, 153-168`（仅支持单轮 Torch CPU 与单一 `--recall-scope`）
- **现状与根因**：
  - 整数验证器限制了 RSI 只能做整数算术玩具任务；单标量 planner 和仅限 Torch CPU 单轮 `replay_fraction` 的研究控制器难以扩展到真实推理任务与 GPU 实验。
- **改造方案**：
  1. 抽离 `Verifier` 协议接口（默认保留 `integer` 验证器，扩展支持 `exact_match` / `numeric_tol` / 外部可插拔校验器）。
  2. 扩展 `planner.py` 支持受限多超参动作空间（如白名单配置 `{replay_fraction, lr, temperature}`，每项均有显式边界校验与回退策略）。
  3. 扩展 `src/research/run.py`：
     - 支持 `--recall-scope` 传入多个源 scope（按源协议字段差异度与复现强度加权排序）；
     - 抽象研究轴（`parameter` + `values`）与执行器适配器，逐步支持多轮 RSI 与 `--backend megatron-patch`（在 GPU 环境下按显式预算运行）。
- **前置依赖与风险**：依赖 `P1-03`、`P1-04`、`P2-05`。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 单测覆盖非整数 verifier、多参数 planner 白名单与越界拒绝、多 `--recall-scope` 优先级排序；
    - 全量单测通过。

#### P3-02 明确 `src/models/` 架构注册与 MoE / Mamba 路线
- **环境边界**：`[ENV: CPU-TORCH]`
- **涉及路径/符号/行号**：
  - `src/models/dense_model.py`（现有唯一完整模型）
  - 新增（按需）：`src/models/registry.py`、`src/models/moe_model.py`（真正实现）
- **现状与根因**：
  - 原 `moe_model.py` 与 `mamba.py` 均为伪实现/空文件（在 `P0-05` 清理后需明确后续模型扩展规范）。
- **改造方案**：
  1. 若需要模型架构对比实验，新增统一模型注册表与最小接口约定（`config`、`forward`、`generate`、`num_parameters`），并可与 `src/train.py --arch {dense,moe}` 联动。
  2. 实现最小教学级 Sparse MoE（Top-K Router + N 个 SwiGLU Expert + 负载均衡 auxiliary loss），附带路由分布、梯度反传与收敛单测。
- **前置依赖与风险**：依赖 `P0-05`、`P2-01`、`P2-02`；若当前研究重心只在训练范式（SFT/RSI/GRPO/OPD）而不在新模型结构，本项可推迟或标记为 `skipped`。
- **验收标准与验证命令**：
  - **改造后目标验收命令**（`[ENV: CPU-TORCH]`）：
    - 单测验证 MoE router top-k 稀疏性、load-balance aux loss 非零且有限、8 步合成数据预训练 loss 稳定下降。

---

### Phase 5（P3）：OPD（On-Policy Distillation）训练链路建设

#### P3-03 设计并实现 OPD 训练与蒸馏契约闭环
- **环境边界**：`[ENV: CPU-TORCH]`（Torch 参考实现与契约单测） / `[ENV: GPU-BRIDGE-VERL]` 或 `[ENV: A800-PATCH]`（后续大规模 GPU 扩展）
- **涉及路径/符号/行号**：
  - 路线图来源：`README.md:267-269`（“增加 OPD 训练，记录 teacher/student、轨迹来源、分词对齐和蒸馏损失配置。”）
  - 新增建议：`src/opd/`（`config.py`、`losses.py`、`align.py`、`run_opd.py`）与 `tests/test_opd.py`
- **现状与根因**：
  - 当前仓库仅有 SFT、RSI（基于外部校验器的过滤式 SFT）与外部 verl GRPO，尚无任何在线/离线策略蒸馏（OPD）能力。
- **改造方案**：
  1. **定义核心契约与元数据（落盘 `opd_config.json` / `summary.json`）**：
     - `teacher` / `student`：各自 `CheckpointRef`（路径、格式、参数量、sha256、验证 teacher 冻结不更新）；
     - `trajectory_source`：明确区分 `student_on_policy`（student 实时 rollout 采样）、`teacher_off_policy`、`mixed`（含配比与采样种子/温度/top-k）；
     - `tokenizer_alignment`：启动前强制校验 teacher 与 student 词表和分词器对齐（首版要求精确一致，输出 `vocab_sha256` 与 `alignment_mode="exact_vocab"`；不一致直接报错拒绝，禁止静默错位计算 KL）；
     - `distillation_loss`：明确记录 `objective`（`reverse_kl` / `forward_kl` / `jsd`）、`temperature`、`sft_alpha`（与监督交叉熵混合权重）、`token_mask`（仅在 response+EOS 有效 token 计算）。
  2. **第一阶段（CPU 可验 Torch 端到端参考实现）**：
     - 复用 `DenseGPT`（含 `P2-01` KV Cache 加速 student on-policy 采样）与 `src/experiment_data.py` 字节词表；
     - 每步由 student 采样 on-policy 轨迹 -> 冻结 teacher 计算逐 token log-probs -> 计算 masked reverse-KL / forward-KL（支持可选温度缩放与可选 verifier 门控）-> 仅更新 student 参数 -> 记录 `metrics.jsonl`（`kl_loss`、`teacher_nll`、`student_nll`、`valid_loss`）并导出标准 `CheckpointRef`。
  3. **第二阶段（GPU 大模型外部轨扩展）**：
     - 在 `scripts/external_train.py` 新增 `verl-opd`（或独立 GPU OPD launcher），复用统一 `RunSummary` / `CheckpointRef` 契约，支持本地 HF teacher/student 权重与显存/并行配置。
- **前置依赖与风险**：强依赖 `P1-01`（per-token mask 口径）、`P2-01`（KV Cache 否则 on-policy 采样过慢）、`P2-02`（灵活模型配置，使 teacher 可比 student 更大）、`P2-05`（统一契约）。
- **验收标准与验证命令**：
  - **改造后目标验收命令（第一阶段本地 CPU）**（`[ENV: CPU-TORCH]`）：
    - `tests/test_opd.py` 验证：
      1. teacher 权重在训练前后参数张量完全不变（逐字节相等）；
      2. 词表或 `max_seq_len` 不对齐时启动前即拒绝并报错；
      3. synthetic teacher -> 较小 student 的 on-policy 蒸馏在有限步数内 `kl_loss` 与验证集 loss 明显下降；
      4. `opd_config.json` 与 `summary.json` 完整记录 `teacher`、`student`、`trajectory_source`、`tokenizer_alignment`、`distillation_loss` 五类契约字段。
    - 执行：`python -B -m unittest discover -s tests -p 'test_opd.py' -v` 全绿。
  - **第二阶段目标验收**（`[ENV: GPU-BRIDGE-VERL]`）：先通过 `--dry-run` 与 mock 单测，再在目标 GPU 节点运行 4 步 smoke 并核对 KL 与验证指标。

---

## 5. 推荐 PR 拆分与环境验收矩阵

### 5.1 建议 PR 拆分顺序（控制单次变更面）

| 批次 | 涵盖条目 | 变更重点 | 回归影响提示 |
| --- | --- | --- | --- |
| **PR-1** | `P0-01`, `P0-02`, `P0-03` | macOS 测试路径修复、`a800_smoke.sh` 跨平台路径、`pyproject.toml` + `numpy` | 零行为破坏，立刻打通 macOS/Linux 本地基础测试。 |
| **PR-2** | `P0-04`, `P0-05` | AutoResearch 指纹收窄（含 schema 兼容）+ 清理坏/重复/空文件 | **先改指纹再清文件**；既有 `memory.sqlite3` 需注意新旧 `scope` 分隔。 |
| **PR-3** | `P0-06`, `P0-07`, `P0-08`, `P0-09`, `P0-10` | RSI / AutoResearch / `external_train.py` 全部 P0 正确性与校验缺陷 | `P0-07` 屏蔽 `PAD`/`UNK` 可能轻微影响 demo 数值，需同步回归 `test_rsi.py`。 |
| **PR-4** | `P1-01`, `P1-02`, `P1-03`, `P1-04`, `P1-05` | 口径统一、Patch 进程组/日志/指标、SQLite 恢复、paired bootstrap 与缓存 | 涉及 `README.md` 参考数值与 `memory.sqlite3` 表结构向后兼容迁移。 |
| **PR-5** | `P2-01`, `P2-02`, `P2-03`, `P2-04` | KV Cache、训练通用化、外部启动器解耦与 GitHub Actions CI | 核心能力升级完成后固化双平台 CI 门禁。 |
| **PR-6+** | `P2-05`, `P3-01`, `P3-02`, `P3-03` | 四轨契约统一、框架扩展与 OPD 蒸馏 | 按业务优先级分模块演进。 |

### 5.2 分环境验收矩阵

| 验证级别 | 所需环境 | 必跑命令（改造后） | 覆盖条目 |
| --- | --- | --- | --- |
| **L0 静态与纯标准库** | `[ENV: CPU-STD]` | `bash -n scripts/a800_smoke.sh`、`python3 -B -m compileall -q src scripts tests`、`python3 -B -m unittest discover -s tests -p 'test_external_train.py' -v` | `P0-01`, `P0-02`, `P0-10`, `P2-03` |
| **L1 本地全量 CPU 单测** | `[ENV: CPU-TORCH]` | `python -B -m unittest discover -s tests -v` + Torch pretrain/SFT & RSI `--demo` & AutoResearch `--demo` 烟测 | Phase 0 ~ Phase 5 全部 CPU 可测逻辑与 mock 契约 |
| **L2 A800 Patch 实机** | `[ENV: A800-PATCH]` | `bash scripts/a800_smoke.sh ../Pai-Megatron-Patch <out> all`、`rollout` probe、单卡 Patch RSI 1 轮 | `P0-02`, `P0-06`, `P1-02`, `P2-01`, `P2-02`, `P3-01` |
| **L3 Bridge + verl 实机** | `[ENV: GPU-BRIDGE-VERL]` | `bridge-pretrain` -> `bridge-export`（含离线本地 `--hf-model`）-> `verl-grpo`（4 步 smoke）及二期 OPD GPU smoke | `P0-10`, `P2-03`, `P3-03` |
| **L4 外部 Planner 联调** | `[ENV: EXTERNAL-DSH]` | `python -m src.rsi.run_round --demo --rounds 2 --planner dsh --output <out>` | `P1-05`, `P3-01` |
