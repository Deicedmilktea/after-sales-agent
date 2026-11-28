# 03｜实验记录与迭代留痕日志（Experiment & Iteration Log）

> **用途**：按里程碑与实验轮次忠实记录环境基线、工具测试、基座摸底、失败轨迹转训练样本、SFT / DPO / GRPO 训练以及 400 题对照评测的全部原始数据与归因结论。严禁事后篡改已记录指标，且禁止记录主机名、用户名、本地绝对路径、真实日程或密钥信息。

---

## Entry #0｜M0 基线｜项目立项与本地单卡硬件基线审计

- **阶段**：M0 立项定稿
- **硬件与系统基线（实测规格，不含用户名/主机名/绝对路径）**：
  - 系统与 CPU/内存：`Ubuntu 24.04 Linux`，`Intel i7-13700K`（24 线程 CPU），RAM `15 GiB`，可用 NVMe 磁盘 `117 GiB`
  - GPU：`NVIDIA GeForce RTX 3060`，总显存 `12,288 MiB`，CUDA Driver `13.2`（扣除桌面与系统常驻占用约 `2.1 GiB` 后，实测空闲可用显存约 `10,093 MiB`）
  - 基础运行时：`Python 3.12.3`、`uv`、`git`、`Node v24.21.0`、`npm`
  - 相对路径与环境策略：本项目将在仓库根目录建立独立隔离 Python 虚拟环境（`./.venv`，安装 `torch`、`transformers`、`peft`、`accelerate`、`langgraph`、`trl`、`bitsandbytes`、`fastapi` 等核心依赖）；基座模型 `Qwen3-4B-Instruct-2507` 将在 M1 阶段按需拉取至本地模型缓存或 `./models/`；所有文档与脚本统一使用相对路径。
- **关键决策冻结**：完成 [00-prd-and-business-sop.md](./00-prd-and-business-sop.md)、[01-architecture-decision-records.md](./01-architecture-decision-records.md)（ADR-01~07）与 [02-system-blueprint-and-eval-spec.md](./02-system-blueprint-and-eval-spec.md)。
- **下一步动作**：进入 M1，搭建项目代码骨架、SQLite 沙箱、11 个业务工具与 unit tests。

---

## 待记录模板区（M1–M5 执行时按实测填入）

### Exp-01｜11 个业务工具单测与标准链路冒烟验证（M1）
- **状态**：✅ 已完成（Gate-1 通过）
- **运行环境实测核验**：`./.venv` 隔离环境（`torch 2.15.0+cu132`、`CUDA=True`、`RTX 3060`、`transformers 5.24.1`、`langgraph 1.2.24`、`peft 0.22.0`、`bitsandbytes 0.50.2`、`trl 1.19.0`、`modelscope 1.40.3`）。
- **验证命令与通过数**：
  - `uv run ruff check src tests scripts` → `All checks passed!`（0 告警）
  - `uv run pytest -v` → **`23 passed in 0.52s`**
    - `tests/test_tools_unit.py`（12 项）：覆盖全部 11 个业务工具的正常输入 + 标准错误/空结果返回码 + 写库前置条件拦截与重复建单保护
    - `tests/test_oracle_chains.py`（4 项）：退货退款（8 工具链 + 跨店满 300 减 50 扣回 `28.57` 实退 `100.00`）、同款换货（6 工具链 + 锁库扣减 `8→7`）、大促价保（5 工具链 + 补差 `79.00`）、政策冲突转人工（0 工单写入 + 1 条 `POLICY_CONFLICT` 升级单）及沙箱 `reset()` 隔离验证
    - `tests/test_langgraph_agent.py`（4 项）：4 节点 LangGraph 状态机、Qwen Hermes `<tool_call>` 解析器、重复调用死循环熔断、原生 `interrupt()` + `Command(resume=...)` HITL 审批/拒绝恢复与 JSONL 落盘
    - `tests/test_scorer.py`（2 项）：`tau-bench` 客观判分器（工具完备/参数/依赖/非法写拦截 + 政策版本一票否决 + 金额精度 + DB Diff）
    - `tests/test_gate20_oracle.py`（1 项）：20 题 Gate-2 基准 Oracle 自洽性 `20/20 (100.0%)`
- **紧凑轨迹 Token 实测（`scripts/measure_exp01_tokens.py`，`cl100k_base` 估算，Qwen3 中文词表将进一步压缩）**：
  - 退货退款 8 工具链（Chain A）：工具调用与回执轨迹 **`1,273 tokens`**，完整多轮对话 **`2,698 tokens`**
  - 同款换货 6 工具链（Chain B）：工具调用与回执轨迹 **`905 tokens`**，完整多轮对话 **`2,192 tokens`**
  - 大促价保 5 工具链（Chain C）：工具调用与回执轨迹 **`838 tokens`**，完整多轮对话 **`2,091 tokens`**
- **发现的 Schema 裁剪调整**：
  - 初始 Pydantic `.model_json_schema()` 为每个参数自动生成冗余 `title` 字段，导致 11 个工具定义共占 `2,579 tokens`（`cl100k_base`）；新增递归 `_strip_titles()` 裁剪后立降 `281 tokens`（降至 `2,298 tokens`，待 Qwen3 分词器拉取完毕后再在 `Exp-02` 中记录真实 Qwen3 Token 数）。
  - 在 `create_aftersales_ticket` 中引入双层写库防线（会话前置检查 + 数据库真源复核 + `hitl_approved` 门禁开关），统一支持离线评测阻断与交互前端 `interrupt()` 审批放行。

### Exp-02｜`Qwen3-4B-Instruct-2507` 基座 20 题摸底门控（M1 Gate）
- **状态**：🕒 待执行
- **门控指标**：
  - 峰值显存 `< 9.5 GiB`（否则评估回退 `Qwen3-1.7B`）
  - 20 题总耗时与单题平均耗时
  - 基座工具正确率 & 终局正确率（核查不存在接入模板 Bug，且存在合理翻车区间供微调对照）
- **典型基座失败分类统计**：选错工具 / 参数漏填 / 引用过期政策 / 跳过凭证建单 / 心算错金额 / 步数耗尽。

### Exp-03｜失败轨迹 → 训练样本转换留痕（对应课程 Step 3 验收）
- **状态**：🕒 待执行
- **记录要求**：至少完整存档 3 条不同失败类型（如「未查凭证直接建单」「串用过期政策版本」「冲突未转人工」）的原始基座失败 JSONL 轨迹、Bad Case 归因、纠偏后的目标工具调用轨迹与对应入库样本 ID。

### Exp-04｜QLoRA SFT 训练与验证集选模（M2）
- **状态**：🕒 待执行
- **记录字段**：`基座模型` / `数据集划分统计 (train/val/test)` / `LoRA rank & alpha & target_modules` / `4-bit 量化配置` / `lr & epochs & batch_size` / `训练时长与峰值显存` / `val loss & val action accuracy 曲线` / `选定 Checkpoint`。

### Exp-05｜400 题独立留出集公平对照评测（M3）
- **状态**：🕒 待执行
- **对比约束**：同题（`test=400`）、同工具、同 System Prompt、同 `temperature=0.0`、同预算（`max_steps=12, max_retries=2`），**仅切换模型权重**。
- **结果汇总表占位**：

| 模型权重版本 | Tool Acc（总） | Outcome Acc（总） | Both Pass | 基础桶 (120) | 跨工具桶 (160) | 异常边界桶 (120) | 平均步数 / 单题耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Instruct-2507 (Base)` | - | - | - | - | - | - | - |
| `Qwen3-4B-Instruct-2507 (SFT)` | - | - | - | - | - | - | - |
| `Δ 提升差值` | - | - | - | - | - | - | - |

### Exp-06（可选进阶）｜三组对照：`Base vs SFT vs SFT+DPO/GRPO`（M4）
- **状态**：🕒 视 M3 异常边界桶表现决定是否启动
- **触发条件**：若 SFT 总指标已稳 ≥85%，为冲刺异常边界极端鲁棒性与丰富实验维度，用 SFT 阶段负样本做 DPO 或局部可验证奖励 GRPO，严格同 400 题复测并补充三组对比结论。
