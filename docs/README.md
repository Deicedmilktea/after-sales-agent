# 电商智能售后履约与工单 Agent — 项目文档中心与工作留痕规范

> **项目定位**：《大模型原理与应用》课程期末项目与开源工程参考（对标场景 06「零售｜售后资格复核与工单」，还原主流电商平台真实逆向履约 SOP），聚焦「垂类小模型微调 + 可验证工具链 + 自动化 Eval + 人机协同工作台」的完整闭环。
>
> **硬件基线**：Ubuntu 24.04 Linux 工作站 / Intel i7-13700K（24 线程 CPU）/ 15 GiB RAM / NVIDIA GeForce RTX 3060 12 GiB（`12,288 MiB`，实测可用显存约 `10,093 MiB`）/ `117 GiB` 可用磁盘 / CUDA 13.2 驱动 / Python 3.12.3 + `uv` + Node v24.21.0。
>
> **仓库定位**：本仓库按 **Public 开源规范**组织文档与代码，严禁提交任何个人隐私、机器指纹、真实日程或密钥配置。

---

## 一、文档导航（Document Map）

| 文档 | 核心内容与第一性作用 | 对应阶段 |
| :--- | :--- | :--- |
| [00-prd-and-business-sop.md](./00-prd-and-business-sop.md) | **立项 PRD 与电商真实逆向履约 SOP**：课程硬指标映射、垂类小模型+工具分工第一性原理、五道售后关卡流程图、三大请求（退货退款/换货/价保）与 6 类异常边界定义、交互式前端工作台原型设计 | M0 立项定稿 |
| [01-architecture-decision-records.md](./01-architecture-decision-records.md) | **第一性原理架构决策记录（ADR-01 ~ ADR-07）**：系统论证为何选电商售后、为何选 LangGraph 而非 AgentScope/LangChain、为何主选 `Qwen3-4B-Instruct-2507`、LLM 与工具的边界、数据合成与防泄漏范式、SFT 与 DPO/GRPO 分阶段策略、前后端权重热切换架构 | M0 决策留痕 |
| [02-system-blueprint-and-eval-spec.md](./02-system-blueprint-and-eval-spec.md) | **系统工程蓝图与评测规范**：LangGraph 状态机与熔断图、11 个自编工具完整 Schema 与错误码、SQLite 可重置沙箱表结构、700 题防泄漏数据集划分、`tau-bench` 风格自动判分器规范与 6 周里程碑排期 | M1–M3 研发与评测 |
| [03-experiment-and-iteration-log.md](./03-experiment-and-iteration-log.md) | **实验记录与迭代留痕日志**：记录每次环境基线核查、工具单测、20 题基座摸底门控、失败轨迹转训练样本案例、QLoRA 训练、400 题对照评测与 Bad Case 归因复盘 | M1–M5 全周期实验 |
| [04-progress-and-sprint-plan.md](./04-progress-and-sprint-plan.md) | **项目进度计划与跨会话交接看板**：压缩版 4-Sprint 执行清单、实时勾选状态、四大门控（Gate-1 ~ Gate-4）与跨会话恢复指引 | 全周期进度总控 |
| [05-presentation-outline-and-demo-script.md](./05-presentation-outline-and-demo-script.md) | **课程汇报讲稿与实机演示脚本（v5.0｜13 页主讲 + 1 技术附录）**：逐页大白话口播词、12 分钟精确时间轴、2 分钟实机演示步骤与 Q&amp;A 显存优化 20 秒备忘 | M5 汇报展示 |
| [presentation.html](./presentation.html) | **交互式 HTML 课堂演示 PPT（v5.0）**：零外部依赖离线可播，统一暖纸白瑞士编辑风（13 主讲 + 1 Q&amp;A 技术附录），支持 `P` 键独立演讲者副屏计时、第 11 页工作台三视图切换放大与内联 SVG 数据图表 | M5 汇报展示 |

---

## 二、工作留痕规范（Work-Trail Governance）

为保证项目具备真实大厂 AI 产品与算法协同的严谨度，避免“拍脑袋改代码、改完忘了为什么改”，本项目强制执行以下三条留痕纪律：

1. **重大技术与产品决策必写 ADR（Architecture Decision Record）**
   - 任何涉及场景范围、框架、基座模型、工具边界、数据集切分或训练策略的选型与变更，必须在 [01-architecture-decision-records.md](./01-architecture-decision-records.md) 中以统一六段式结构记录：`第一性问题与约束 → 刚性需求拆解 → 候选方案匹配矩阵 → 核心推导与取舍 → 已知代价与缓解 → 复审触发条件（Gate）`。
2. **实验、评测与 Bad Case 纠偏必入 Log**
   - 每一次工具单测、基座摸底、训练 Run、对照评测和错误轨迹转正样本，必须在 [03-experiment-and-iteration-log.md](./03-experiment-and-iteration-log.md) 中保留时间戳、输入配置、权重版本、关键指标与归因结论，做到“可复现、可回溯、可对照”。
3. **严格防泄漏与公平对照红线**
   - 所有对照组（`Base` vs `SFT` vs 可选 `SFT+DPO/GRPO`）必须共用完全一致的题目、工具实现、System Prompt、采样参数与步数/重试预算，**只允许切换模型权重**；留出测试集（`test`）禁止以任何形式参与 Prompt 调优、样本合成或错题纠偏。

---

## 三、文档资产对课程验收、汇报展示与工业界设计的映射

| 产出模块 | 对应课程验收要求（Step 1–4 & 交付清单） | 对应汇报展示章节 | 对应工业级 Agent 产品与工程要点 |
| :--- | :--- | :--- | :--- |
| [00-prd-and-business-sop.md](./00-prd-and-business-sop.md) | Step 1（明确用户、核心功能、输入/可验收输出）；Step 2（多请求、正常/异常链路） | **P1 业务痛点与真实 SOP 抽象**（为什么传统单轮客服必翻车） | 业务流程拆解、B/C 端风险控制（确认卡 / HITL）、产品原型与工作台设计 |
| [01-architecture-decision-records.md](./01-architecture-decision-records.md) | Step 1（框架选型与本地可微调基座说明）；Step 3（训练路线选择与防过拟合设计） | **P2 技术架构与第一性选型权衡**（LangGraph / Qwen3-4B / Neuro-Symbolic） | 技术判断力（算力成本与延迟权衡、确定性外置、防数据泄漏设计） |
| [02-system-blueprint-and-eval-spec.md](./02-system-blueprint-and-eval-spec.md) | Step 2（≥8 工具、≥5 工具链）；Step 4（≥300 留出评测、客观自动判分规则） | **P3 工具契约与自动化 Eval 体系**（11 工具 + `tau-bench` 状态判分） | Tool Schema 设计规范、多维 Eval 指标体系构建（过程指标 + 终局指标） |
| [03-experiment-and-iteration-log.md](./03-experiment-and-iteration-log.md) | Step 3（失败轨迹转训练样本、日志与划分）；Step 4（两组同题对比与未达标/错例分析） | **P4 基座翻车 → 微调跃迁 → Bad Case 复盘与实机演示** | 数据飞轮与迭代闭环（Bad Case 归因：区分工具缺陷 vs 模型能力瓶颈） |

---

## 四、Public 仓库隐私隔离规范

由于本仓库面向公开托管，所有文档、配置与代码提交前必须遵守以下隔离红线：

1. **禁止提交个人身份与联系方式**：不得包含邮箱、手机号、课程收件人信息、个人简历或前雇主内部细节。
2. **禁止提交用户名、主机名与本机绝对路径**：硬件配置与运行时版本可如实记录，但严禁出现系统用户名、主机名和本机绝对路径（统一使用仓库相对路径，如 `./docs/`、`./private/course-docs/`、`./.venv/`）。
3. **禁止提交真实日历日程与密钥**：排期统一采用相对里程碑（`Week 1` ~ `Week 6` / `M0` ~ `M5`）；模型版本与模拟业务数据使用语义化编号（如 `POL-v1.0`）；所有 API Key、Token 仅通过本地 `.env` 读取（模板写入 `.env.example`）。
4. **私有材料物理隔离与跨会话索引**：助教原始作业要求文件及其提取文本统一存放在 `./private/course-docs/`（已通过 `.gitignore` 的 `private/` 规则忽略，不进入 Public 仓库），后续新开会话可直接读取该目录下的文件；个人汇报讲稿或临时调试附件亦放在 `./private/` 下。
