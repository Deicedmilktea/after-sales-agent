# 电商智能售后履约与工单 Agent（E-Commerce After-Sales Agent）

面向真实电商逆向履约 SOP 的本地可微调智能体系统，构建「**垂类小模型微调（`Qwen3-4B-Instruct-2507` QLoRA） + 11 个可验证确定性业务工具 + LangGraph 状态机与 HITL 门禁 + `tau-bench` 风格 400 题留出评测 + 可视化对照工作台**」完整工程闭环。

## 核心特性

- **真实逆向履约五道关卡**：覆盖退货退款（含多件拆单与跨店满减分摊）、同款换货锁库、大促价保与 6 类高危异常/边界拦截（缺凭证、新旧政策版本并存、不可价保活动排除、换货缺货、风控/冲突转人工）。
- **确定性外置与单卡热切换**：时间窗口、版本化政策匹配、满减分摊算账、库存与写库拦截全部由 Python 规则引擎 + 可重置 SQLite 沙箱执行；单张 RTX 3060 12GB 通过 PEFT Adapter 热切换实现 `Base` vs `Fine-tuned` 严格公平对照。
- **可审计工程留痕**：全部立项 PRD、架构决策（ADR-01~07）、系统蓝图、实验日志与动态进度计划均沉淀在 `./docs/`。

## 项目文档导航

请从 [docs/README.md](./docs/README.md) 开始阅读：

- [00-prd-and-business-sop.md](./docs/00-prd-and-business-sop.md)：立项 PRD、五道售后关卡 SOP 与工作台原型
- [01-architecture-decision-records.md](./docs/01-architecture-decision-records.md)：第一性原理架构决策记录（ADR-01 ~ ADR-07）
- [02-system-blueprint-and-eval-spec.md](./docs/02-system-blueprint-and-eval-spec.md)：LangGraph 状态机、11 工具规范、SQLite 沙箱与 400 题自动判分标准
- [03-experiment-and-iteration-log.md](./docs/03-experiment-and-iteration-log.md)：基线审计、单测、基座摸底、错题转样本、训练与对照实验日志
- [04-progress-and-sprint-plan.md](./docs/04-progress-and-sprint-plan.md)：4-Sprint 动态进度计划与跨会话交接看板

## 快速开始

```bash
# 1. 创建隔离环境并安装依赖
uv sync

# 2. 从 ModelScope 拉取本地基座权重（默认保存至 ./models/Qwen3-4B-Instruct-2507）
uv run python scripts/download_model.py

# 3. 运行 11 个业务工具与标准调用链单元测试
uv run pytest
```
