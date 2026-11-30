# 04｜项目进度计划与跨会话交接看板（Sprint Plan & Progress Tracker）

> **定位**：本项目动态进度总控文档，用于追踪「已完成 / 进行中 / 待办」任务清单、关键门控（Gate）结论与跨会话接续上下文。
>
> **总目标与压缩节奏**：将原 6 周参考蓝图压缩为 **4 个高密度 Sprint（预计 8–10 天完工）**，确保课程验收硬指标、现场汇报演示与工程化展示作品集全部高质量闭环。

---

## 一、当前状态速览（Status Snapshot）

- **当前所处阶段**：`全周期收官完成（M0 ~ Sprint 4.4 全部闭环｜可随时交付课程答辩与作品集展示）`
- **已完成里程碑**：`M0`、`Sprint 1`、`Sprint 2`、`Sprint 3（Exp-05 SFT + Exp-06 零泄漏 Step-DPO 及 max_steps=16 公平校准大捷：94.75% Tool / 90.50% Outcome / 89.50% Both，全分桶与未见 POL-v3.x 全面突破 80%+）`、`Sprint 4（三阶段对比工作台 Chrome E2E 验收 + 冷启动交付包与单题复跑脚本 + ./private/ 汇报与简历素材全部闭环）`
- **当前正在推进**：
  - 全部计划任务已 100% 闭环；后续按需直接进入答辩演练与项目迭代。
- **已确认工程约定**：
  - 基座下载源：**ModelScope**（`Qwen/Qwen3-4B-Instruct-2507`）
  - Layer 3 买家口语化改写策略：采用**轻量模型子 Agent 批量改写**（参考开源中文电商客服口语特征，如 JDDC 风格）+ **确定性正则/脚本强校验**（确保订单号、金额、诉求与 Oracle 真源 100% 一致）
  - 公开仓库红线：严禁在文档/代码中出现个人隐私、用户名、主机名、绝对路径、真实日历日期或密钥
  - Git 提交规范：统一使用英文 `Prefix: Details` 格式（如 `feat: ...`、`docs: ...`、`eval: ...`、`fix: ...`、`chore: ...`）

---

## 二、全周期 Sprint 任务清单

### M0｜立项 PRD、架构决策与工程蓝图（已完成）
- [x] 完成立项 PRD 与电商五道逆向履约 SOP（`./docs/00-prd-and-business-sop.md`）
- [x] 完成第一性原理架构决策记录 ADR-01 ~ ADR-07（`./docs/01-architecture-decision-records.md`）
- [x] 完成系统蓝图、11 工具契约、10 表 Schema 与评测规范（`./docs/02-system-blueprint-and-eval-spec.md`）
- [x] 建立实验日志基线与本地硬件审计 Entry #0（`./docs/03-experiment-and-iteration-log.md`）
- [x] 建立 `.gitignore` 隐私与权重隔离规则
- [x] 建立动态进度计划与交接文档（`./docs/04-progress-and-sprint-plan.md`）

---

### Sprint 1（Day 1–2）｜底座基建、11 工具、LangGraph 与基座 20 题摸底（对应 M1）
- [x] **1.1 环境与仓库骨架**：建立 `pyproject.toml`、`.env.example`、`./.venv`（`uv` 管理，`torch 2.15.0+cu132` CUDA 就绪）及 `src/` / `tests/` / `scripts/` / `configs/` 目录结构
- [x] **1.2 基座权重拉取**：通过 ModelScope 下载 `Qwen/Qwen3-4B-Instruct-2507` 到 `./models/Qwen3-4B-Instruct-2507` 并校验完整（3 shards，`7.51 GiB`）
- [x] **1.3 SQLite 10 表沙箱与单一真源规则引擎**：实现建表、只读快照/事务级快速重置、版本化政策匹配、跨店满减分摊与运费/风控/价保/库存确定性逻辑
- [x] **1.4 11 个业务工具与紧凑 Schema**：完整实现 `get_order_detail` ~ `escalate_to_human` 全部 11 工具、紧凑回执裁剪、标准错误码与前置条件写库拦截
- [x] **1.5 工具单测与三条标准链路冒烟（Exp-01）**：11 工具正常+异常与三条标准链路 + 状态机 + 判分器 + 20 题 Oracle 共 `23 passed`，已回写 `Exp-01`
- [x] **1.6 LangGraph 4 节点状态机与本地推理适配器**：实现显式 `StateGraph`（`agent_node` / `tool_node` / `hitl_gate_node` / `fallback_end_node`）、`max_steps=12`、`max_retries=2` 死循环熔断、`LocalQwenChatAdapter`、`configs/eval_config.yaml` 与 JSONL 轨迹落盘
- [x] **1.7 基座 20 题摸底门控（Exp-02 Gate）**：实跑 20 题完成，峰值显存 `3.51 GiB`（≪ `9.5 GiB`）、单题均值 `23.4s`，Tool Acc `30.0%` / Outcome Acc `35.0%` / Both `30.0%`，确认锁定 `Qwen3-4B-Instruct-2507` 并已回写 `Exp-02`

---

### Sprint 2（Day 3–5）｜700 题防泄漏数据管线、错题纠偏与 QLoRA SFT（对应 M2）
- [x] **2.1 确定性场景生成器与规则专家 Oracle**：已自动合成 `train=250 / val=50 / test=400` 沙箱与 0 幻觉实跑 Oracle 轨迹（`700/700 = 100%` 通过 `tau-bench` 判分器）
- [x] **2.2 防泄漏红线自检脚本**：已通过 `verify_no_leakage` 与 `tests/test_dataset_pipeline.py`（6 类实体/价格池零重叠，`POL-v3.0` 81 题 + `POL-v3.1` 91 题及 3 类多异常叠加组合严格留出在 `test`）
- [x] **2.3 买家口语化改写与一致性核验**：14 路并行 `flash_lite` 子 Agent 完成 700 题 JDDC/淘宝风格口语改写，经 `validate_colloquial.py` 防泄露与实体强校验（`train 250/250`、`val 50/50`、`test 398/400` 应用，2 条异常自动回退）
- [x] **2.4 失败轨迹 → 训练样本转换（Exp-03）**：将 14 条 Gate-20 基座真实失败轨迹纠偏验真为 `data/exp03_failure_corrections_sft.jsonl`，归档 4 类典型失败-纠偏案例并回写 `Exp-03`
- [x] **2.5 QLoRA SFT 训练与验证集选模（Exp-04）**：完成 4-bit NF4 Sparse Assistant-Only QLoRA 训练（`1.5 epochs / 50 steps`，峰值显存 `7.11 GiB`，`best_eval_loss=0.0515`），导出 `./adapters/qwen3-4b-sft`；单卡热切换验收 `Gate-20` `20/20 (100%)`，未见 `val` 50 题 **`96.0% Tool / 94.0% Outcome / 92.0% Both`**（异常桶 Outcome `100%`），已回写 `Exp-04`

---

### Sprint 3（Day 6–7）｜400 题公平对照评测、Bad Case 归因与进阶对齐（对应 M3）
- [x] **3.1 `tau-bench` 风格客观自动判分器**：已实现 Tool Accuracy（4 项硬条件）与 Outcome Accuracy（逐件结论 + 政策版本一票否决 + 0.00 金额精度 + DB Diff）及可断点续跑评测脚本（`scorer.py`、`run_eval_split.py`、`compare_eval_reports.py`）
- [x] **3.2 400 题全量公平对照评测（Exp-05）**：已完成 `Base` vs `SFT` 400 题同配置对照（共 800 次实跑），Tool Acc `18.75% → 90.50% (+71.75%)`，Outcome Acc `23.25% → 85.75% (+62.50%)`，Both Pass `18.50% → 83.00% (+64.50%)`，未见 `POL-v3.x` 政策保真度 `98.3%`，已回写 `Exp-05` 深度归因
- [x] **3.3 进阶对齐与三组对照（Exp-06 零泄漏 Step-DPO + RPO + `max_steps=16` 公平校准）**：独立合成零泄漏 `dpo_mine` 池（`120` 题，0 `POL-v3.x`、0 实体重叠），On-Policy 挖掘 `35` 条因果分叉 Step-DPO 偏好对，单卡峰值 `5.27 GiB` 训完 `./adapters/qwen3-4b-dpo`；校准三组统一 `max_steps=16` 后，400 题留出集三段演进达到 **`Base 18.50% → SFT 83.75% → SFT+Step-DPO 89.50% Both`**（Tool **`94.75%`** / Outcome **`90.50%`** / 跨工具桶 **`80.62%`** / 异常桶 **`90.83%`** / 未见 `POL-v3.x` **`81.21%`**），已回写 `Exp-06`

---

### Sprint 4（Day 8–10）｜可视化工作台、提交包复跑与汇报准备（对应 M4–M5）
- [x] **4.1 FastAPI 推理与评测后端**：已实现无缓冲真流式 SSE（节点级工具卡片 + Token 级打字机答复）、单卡 PEFT 热切换、`Base vs Fine-tuned` 同题双跑、LangGraph `interrupt()` HITL 挂起/批准升级建单/拒绝零写库接口与 400 题 Eval 下钻接口（`pytest` `28/28` 通过）
- [x] **4.2 Next.js / React 售后履约工作台**：已实现四大联动视图（同题左右 PK 台、政策版本高亮证据流、HITL 高危确认卡抽屉、400 题 Eval 大盘与 Bad Case Diff）及单端口无缓冲流式代理（适配远程端口转发），实机 Chrome DevTools 全 3 Tab E2E 验收通过（0 Console 报错、0 告警）
- [x] **4.3 课程交付包冷启动复跑验收**：已补齐单题三权重 CLI 复跑脚本（`scripts/replay_single_case.py`）、更新根目录 `README.md` 三阶段战报与一键复现指引，完成全仓库隐私红线扫描（0 泄漏）与 `pytest` `31/31` + `ruff` `0` 报错终检
- [x] **4.4 汇报演示准备与作品集提炼**：已在 `./private/`（严格 `.gitignore` 隔离）完成 12 页答辩 PPT 逐页大纲、3 分钟实机演示剧本与防翻车兜底方案，以及面向产品/技术评审的核心简历叙事与 10 题高频追问应答

---

## 三、关键门控（Gates）与变更日志

| Gate | 检查内容 | 通过标准 | 当前状态 |
| :--- | :--- | :--- | :---: |
| **Gate-1（Exp-01）** | 11 工具单测与 3 条标准链路 | 正常+异常全绿；8 步轨迹 Token 稳定在 `2,000–3,000` 内 | ✅ 已通过（`23/23`） |
| **Gate-2（Exp-02）** | `Qwen3-4B-Instruct-2507` 20 题摸底 | 峰值显存 `< 9.5 GiB`；单题耗时可控；工具格式无接入 Bug 且存在真实提升空间 | ✅ 已通过（`3.51 GiB` / Base `30%`） |
| **Gate-3（防泄漏）** | 700 题切分与 Oracle 一致性 | `train/val/test` 零实例重叠；`POL-v3.x` 仅在 `test`；Oracle 100% 通过自身判分器 | ✅ 已通过（`700/700`） |
| **Gate-4（Exp-05 / 06）** | 400 题三组公平对照 | Tool Acc 与 Outcome Acc 均 ≥ 80%（冲刺 ≥ 85%）；严格仅切权重 | ✅ 已超额通过（SFT `90.50%/86.75%` → **Step-DPO `94.75%/90.50%`**） |

---

## 四、跨会话接续说明（Session Handoff Notes）

- **最新交接点**：M0 ~ Sprint 4 全周期 100% 闭环（400 题留出集三阶段公平对照 `18.50% → 83.75% → 89.50% Both`、`Tool 94.75% / Outcome 90.50%`，实时流式三阶段工作台 Chrome E2E 全通，`README` 与 `./private/` 汇报/简历素材齐备，Git 工作区干净无隐私泄漏）。
- **下次恢复会话必读顺序**：先读本文件（`./docs/04-progress-and-sprint-plan.md`）确认勾选状态与最新交接点，再按需查阅 `./docs/02-system-blueprint-and-eval-spec.md` 与 `./docs/03-experiment-and-iteration-log.md`。
