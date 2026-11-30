# 电商智能售后履约与工单 Agent（E-Commerce After-Sales Agent）

面向真实电商逆向履约 SOP 的本地可微调智能体系统，构建「**垂类小模型两阶段后训练（`Qwen3-4B-Instruct-2507` QLoRA SFT → 零泄漏 Step-DPO + RPO）+ 11 个可验证确定性业务工具 + LangGraph 4 节点状态机与 HITL 门禁 + `tau-bench` 风格 400 题防泄漏留出评测 + 实时流式三阶段对照工作台**」完整工程闭环。

---

## 一、400 题独立留出集（`test`）三阶段公平对照战报

> **严格公平对照约束**：`Base`、`QLoRA SFT`、`SFT + Step-DPO` 三组完全锁定同一份 [configs/eval_config.yaml](./configs/eval_config.yaml)（相同 System Prompt、11 个工具契约、`temperature=0.0`、`max_steps=16`、`max_repeat_same_call=2` 与可重置 SQLite 沙箱快照），**仅通过 PEFT Adapter 热切换模型权重**。
>
> **防泄漏强审计**：`train (250)` / `val (50)` / `test (400)` / `dpo_mine (120)` 四池在用户、订单、子商品、SKU、商品名与单价段**零重叠**；未见新政策 `POL-v3.0` / `POL-v3.1` 与 3 类零样本多异常复合原型（`C8` / `C9` / `E12`）严格仅存在于 `test`。

| 模型权重版本 | Tool Acc（总） | Outcome Acc（总） | **Both Pass（总）** | 基础单品桶 (120) | 跨工具多件桶 (160) | 异常边界桶 (120) | 未见 `POL-v3.x` (165) | 推理峰值显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Instruct-2507 (Base)` | `18.50%` | `23.50%` | `18.50%` | `0.00%` | `1.25%` | `60.00%` | `12.12%` | `3.33 GiB` |
| `Qwen3-4B (QLoRA SFT)` | `90.50%` | `86.75%` | `83.75%` | `100.00%` | `71.25%` | `84.17%` | `72.12%` | `3.42 GiB` |
| **`Qwen3-4B (SFT + Step-DPO)`** | **`94.75%`** | **`90.50%`** | **`89.50%`** | **`100.00%`** | **`80.62%`** | **`90.83%`** | **`81.21%`** | **`3.43 GiB`** |
| **Δ（Step-DPO vs SFT）** | **`+4.25%`** | **`+3.75%`** | **`+5.75%`** | `0.00%`（零遗忘） | **`+9.37%`** | **`+6.66%`** | **`+9.09%`** | `+0.01 GiB` |
| **Δ（总提升 vs Base）** | **`+76.25%`** | **`+67.00%`** | **`+71.00%`** | **`+100.00%`** | **`+79.37%`** | **`+30.83%`** | **`+69.09%`** | — |

- **验证集 `val`（50 题）**：`SFT + Step-DPO` 达到 **`96.0% Tool / 96.0% Outcome / 94.0% Both`**。
- **未见新政策泛化**：剥离 44 道刻意留出的零样本超纲复合题后，121 道常规 `POL-v3.x` 新政策题达 **`95%+` 通过率**，证明模型是在实时读取工具回执而非死背训练集规则。

---

## 二、核心架构与单卡 12GB 工程亮点

- **五道逆向履约 SOP + 确定性外置**：退货退款（含多件拆单与跨店满减分摊扣回）、同款换货锁库、大促价保与 6 类高危异常拦截（缺凭证、新旧政策并存、排除活动拒保、换货缺货、高危风控仅退款、政策冲突与大额拦截），所有金额/日期/写库门禁由 Python 规则引擎 + 10 表 SQLite 沙箱执行。
- **显式 4 节点 LangGraph 状态机**：`agent_node` → `tool_node` → `hitl_gate_node`（原生 `interrupt()` / `Command(resume=...)` 实现 ≥¥500 大额审批卡批准升级建单与拒绝零写库）→ `fallback_end_node`（`max_steps=16` + `max_repeat_same_call=2` 熔断）。
- **单张 12GB 消费级 GPU 训推优化**：
  - **Sparse Assistant-Only LM Head**：仅对非 `-100` 的 assistant token 位置投影 151,936 大词表，QLoRA SFT 峰值显存压至 **`7.11 GiB`**；
  - **预计算参考 log-prob + 1-序列等价拆分反传 Step-DPO + RPO（`rpo_alpha=0.2`）**：Step-DPO 训练峰值显存仅 **`5.27 GiB`**，22 分钟即完成二阶段纠偏且基础桶 `100%` 零遗忘；
  - **LCP 前缀 KV Cache 复用 + 单卡 PEFT 热切换**：多步工具轨迹共享公共前缀 KV，单题推理从 `25s` 提速至 `~15s`，显存恒定 `~3.4 GiB`。

---

## 三、项目文档与交付索引

全部立项、架构、评测与实验留痕均沉淀在 `./docs/`（请从 [docs/README.md](./docs/README.md) 开始阅读）：

- [00-prd-and-business-sop.md](./docs/00-prd-and-business-sop.md)：立项 PRD、五道售后关卡 SOP 与工作台原型
- [01-architecture-decision-records.md](./docs/01-architecture-decision-records.md)：第一性原理架构决策记录（ADR-01 ~ ADR-07）
- [02-system-blueprint-and-eval-spec.md](./docs/02-system-blueprint-and-eval-spec.md)：LangGraph 状态机、11 工具规范、10 表 Schema 与 `tau-bench` 判分标准
- [03-experiment-and-iteration-log.md](./docs/03-experiment-and-iteration-log.md)：硬件审计与 Exp-01 ~ Exp-06 全周期实验日志
- [04-progress-and-sprint-plan.md](./docs/04-progress-and-sprint-plan.md)：4-Sprint 动态进度与验收看板

---

## 四、冷启动复现与一键运行指南

### 1. 环境初始化与单测验收

```bash
# 安装隔离 Python 依赖（推荐 Python 3.12 + uv）
uv sync

# 拉取本地基座权重（默认从 ModelScope 下载至 ./models/Qwen3-4B-Instruct-2507）
uv run python scripts/download_model.py

# 运行 31 项全量单测（11 工具、LangGraph HITL、防泄漏审计、Step-DPO 拆分反传梯度等价性、SSE 接口）
uv run pytest -v
```

### 2. 训练与 400 题留出评测复现

```bash
# Stage 1: QLoRA SFT 训练（输出 ./adapters/qwen3-4b-sft）
uv run python scripts/train_sft_qlora.py \
  --train-file data/train_oracle_sft.jsonl \
  --extra-train-file data/exp03_failure_corrections_sft.jsonl \
  --val-file data/val_oracle_sft.jsonl

# Stage 2: 零泄漏 Step-DPO + RPO 对齐（输出 ./adapters/qwen3-4b-dpo）
uv run python scripts/train_step_dpo.py \
  --pairs-file data/step_dpo_pairs.jsonl \
  --init-adapter adapters/qwen3-4b-sft \
  --adapter-dir adapters/qwen3-4b-dpo

# 400 题留出集公平对照评测（可分别指定 base / sft / aligned）
uv run python scripts/run_eval_split.py --split test --variant aligned
uv run python scripts/compare_eval_reports.py \
  --base outputs/eval/test_base/report.json \
  --sft outputs/eval/test_sft/report.json \
  --aligned outputs/eval/test_aligned/report.json
```

### 3. 命令行单题三权重即时复跑对比

```bash
# 仅切 LoRA 权重，单卡同题复跑 Base vs SFT vs SFT+Step-DPO
uv run python scripts/replay_single_case.py --case-id TE_CRS_0129
```

### 4. 启动交互式可视化工作台（真流式 SSE + HITL 确认卡 + 400 题看板）

```bash
# 终端 1：启动 FastAPI 推理与评测后端（监听 127.0.0.1:8000）
uv run uvicorn aftersales_agent.api.server:app --host 127.0.0.1 --port 8000

# 终端 2：编译并启动 Next.js 15 工作台前端（访问 http://localhost:3000，支持单端口远程转发）
cd frontend && npm install && npm run build && npm run start
```
