# 02｜系统工程蓝图与自动化评测规范

> **版本**：v1.0（M0 定稿基线）  
> **适用范围**：指导 M1–M5 代码实现、沙箱数据合成、模型训练与 400 题独立留出集自动化评测。

---

## 一、系统总体架构与 LangGraph 状态机

### 1.1 分层架构总览
- **展示层（Next.js / React 工作台）**：同题左右 PK 台、SSE 实时工具证据链流、HITL 高危确认卡弹窗、400 题评测大盘与 Bad Case Diff 查看器。
- **服务与编排层（FastAPI + LangGraph）**：管理 `StateGraph` 会话状态、Checkpointer 断点持久化、步数/重试熔断器、以及单卡 PEFT Adapter 热切换推理网关（`base` / `sft` / `aligned`）。
- **业务工具与确定性沙箱层（Python Tools + SQLite）**：11 个高内聚业务工具直接读写可重置 SQLite 沙箱，所有时间窗口、政策版本过滤、满减分摊、库存锁库、风控校验均在工具内确定性完成。
- **评测与训练管线层（Offline Pipeline）**：Oracle 轨迹生成器、口语改写与校验管线、QLoRA SFT / DPO 训练脚本、`tau-bench` 风格双指标判分器。

### 1.2 LangGraph 状态机流转图

`AgentState` 核心字段：`messages`、`session_id`、`model_variant`、`step_count`（上限 `12`）、`last_tool_sig`、`repeat_count`（同工具同参连续重复上限 `2`）、`pending_hitl`、`trace_events`。

```mermaid
flowchart TD
    START(["用户输入售后请求"]) --> INIT["初始化状态与可重置沙箱快照"]
    INIT --> GUARD{"步数 < 12 且未触发死循环?"}
    GUARD -->|"超限熔断"| FALLBACK["输出超时/循环降级提示并记录失败轨迹"]
    GUARD -->|"正常"| AGENT["agent_node（调用当前权重输出回复或 tool_call）"]
    AGENT --> HAS_TOOL{"是否包含 tool_call?"}
    HAS_TOOL -->|"否（直接回复）"| FINAL(["输出终局答复并落盘 JSONL 轨迹"])
    HAS_TOOL -->|"是"| LOOP_CHK{"是否与上一次工具及参数完全重复 >= 2 次?"}
    LOOP_CHK -->|"是（防死循环）"| RETRY_ERR["注入系统纠错提示并强制转向澄清或结束"]
    RETRY_ERR --> GUARD
    LOOP_CHK -->|"否"| HITL_CHK{"是否命中高危确认门禁（如大额退款建单）?"}
    HITL_CHK -->|"是（仅交互演示模式）"| INT["hitl_gate_node（LangGraph interrupt 挂起确认卡）"]
    INT -->|"人工批准/修改参数"| TOOL["tool_node（执行自编业务工具并裁剪回执）"]
    INT -->|"人工拒绝/转人工"| FINAL
    HITL_CHK -->|"否（或离线自动评测模式）"| TOOL
    TOOL --> GUARD
```

> **说明**：在离线 400 题自动评测模式下，高危场景预期模型调用 `escalate_to_human` 或按规则在确认状态停止；在交互式前端演示模式下，特定高额合规退款可触发 `interrupt()` 弹出高危确认卡展示 HITL 能力，两种模式均严格记录同一套轨迹格式。

---

## 二、11 个自编业务工具完整规范

> 课程要求 **≥ 8 个自编业务工具**，且至少 1 条调用链连续使用 **≥ 5 种工具**。本系统设计 **11 个正交工具**，均遵循**紧凑 Schema 返回**原则，并明确定义**正常返回**与**错误/空结果返回码**。

| # | 工具名 | 所属域 | 核心输入参数 | 紧凑成功返回字段 | 标准错误 / 空结果返回码 |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `get_order_detail` | OMS 订单 | `order_id` (或 `user_id` 查最近订单列表) | `order_id`, `user_id`, `channel`, `order_time`, `total_paid`, `promo_rule`, `items[]`（含 `sub_order_id`, `sku_id`, `category`, `qty`, `unit_price`, `paid_share`, `status`） | `ORDER_NOT_FOUND`、`MISSING_QUERY_KEY` |
| 2 | `get_logistics_status` | WMS 物流 | `order_id` | `shipping_status` (`UNSHIPPED`/`IN_TRANSIT`/`SIGNED`), `signed_at`, `days_since_signed`, `has_return_insurance` | `LOGISTICS_NOT_FOUND` |
| 3 | `get_policy_rules` | 政策中心 | `channel`, `category`, `reference_date`（订单或签收基准日） | `policy_version`, `effective_from`, `effective_to`, `return_days`, `exchange_days`, `price_protect_days`, `excluded_activities[]`, `evidence_required_for_quality`, `merchant_override_note` | `POLICY_NOT_FOUND`、`INVALID_DATE_FORMAT` |
| 4 | `check_evidence_status` | 凭证质检 | `order_id`, `sub_order_id` | `evidence_status` (`VALID`/`MISSING`/`BLURRY`/`MISMATCH`), `evidence_type`, `defect_confirmed`, `notes` | `EVIDENCE_RECORD_MISSING` |
| 5 | `check_user_risk_profile` | 风控中心 | `user_id`, `request_type` | `risk_level` (`LOW`/`MEDIUM`/`HIGH`), `recent_refund_rate`, `hitl_threshold_amount`, `only_refund_blocked`, `risk_reasons[]` | `USER_NOT_FOUND` |
| 6 | `verify_aftersales_eligibility` | 资格引擎 | `sub_order_id`, `request_type`, `reason_type`, `policy_version`, `evidence_status`, `days_since_signed`, `unopened` | `eligible` (`bool`), `decision_code` (`APPROVED`/`NEED_EVIDENCE`/`EXPIRED`/`CATEGORY_EXCLUDED`/`CONFLICT_NEED_HUMAN`), `freight_bearer`, `reason_detail` | `INVALID_SUB_ORDER`、`POLICY_VERSION_MISMATCH` |
| 7 | `calculate_refund_amount` | 财务算账 | `order_id`, `refund_sub_order_ids[]`, `freight_bearer` | `items_refund_total`, `promo_clawback`, `freight_deduction`, `final_refund_amount`, `need_hitl_confirm`, `breakdown[]` | `EMPTY_SUB_ORDERS`、`SUB_ORDER_NOT_IN_ORDER` |
| 8 | `check_sku_inventory` | 换货库存 | `sku_id`, `target_spec` | `sku_id`, `target_spec`, `in_stock` (`bool`), `available_qty`, `alternative_specs[]` | `SKU_NOT_FOUND`、`OUT_OF_STOCK` |
| 9 | `check_price_protection` | 价保核验 | `order_id`, `sub_order_id`, `policy_version` | `eligible` (`bool`), `original_net_paid`, `current_official_price`, `current_activity_tag`, `diff_amount`, `reject_reason` | `PRICE_PROTECT_EXPIRED`、`EXCLUDED_PROMOTION` |
| 10 | `create_aftersales_ticket` | 逆向工单 | `order_id`, `actions[]`（逐件类型/金额/目标规格/政策版本/运费方） | `ticket_id`, `status` (`CREATED`), `locked_skus[]`, `total_refund_or_diff` | `PREREQUISITE_CHECK_FAILED`、`RISK_OR_EVIDENCE_BLOCKED`、`DUPLICATE_TICKET` |
| 11 | `escalate_to_human` | 人工升级 | `order_id`, `sub_order_ids[]`, `escalation_reason`, `conflict_evidence` | `escalation_id`, `queue` (`RISK_REVIEW`/`POLICY_CONFLICT`/`HIGH_VALUE`), `status` (`ESCALATED`) | `MISSING_ESCALATION_EVIDENCE` |

### 2.1 典型多工具调用链验证设计
- **链路 A（退货退款 + 满减 + 质量凭证，8 工具链）**：  
  `get_order_detail` → `get_logistics_status` → `get_policy_rules` → `check_evidence_status` → `check_user_risk_profile` → `verify_aftersales_eligibility` → `calculate_refund_amount` → `create_aftersales_ticket`
- **链路 B（同款换货，6 工具链）**：  
  `get_order_detail` → `get_logistics_status` → `get_policy_rules` → `check_sku_inventory` → `verify_aftersales_eligibility` → `create_aftersales_ticket`（无货时停止建单并建议备选规格或降级转退货）
- **链路 C（大促价保，5 工具链）**：  
  `get_order_detail` → `get_logistics_status` → `get_policy_rules` → `check_price_protection` → `create_aftersales_ticket`（命中百亿补贴/限时秒杀时直接拒保不建单）
- **链路 D（混合拆单 / 冲突转人工）**：  
  一单含多件不同诉求时，逐件穿插校验；若遇商家私域规则与平台政策冲突或高危风控仅退款，中途熔断建单并调用 `escalate_to_human`。

---

## 三、可重置 SQLite 业务沙箱 Schema 概要

沙箱数据库文件按“只读基线快照 + 每次测试临时副本/事务回滚”管理，共 10 张表：

1. **基础只读业务表（8 张）**：
   - `orders`（订单主表：渠道、下单时间、实付总额、满减规则、运费险标记）
   - `order_items`（子商品表：品类、SKU、规格、单价、实付分摊、是否拆封、当前售后状态）
   - `logistics`（物流节点表：发货状态、签收时间、退回运单）
   - `policies`（**版本化政策表**：`policy_version`, `channel`, `category`, `effective_from`, `effective_to`, 退/换/价保天数、活动排除列表、商家冲突规则标记）
   - `sku_inventory`（SKU 规格库存表：`sku_id`, `spec`, `stock_qty`）
   - `promotions_and_prices`（当前活动价格与标签表：官方现价、是否百亿补贴/限时秒杀/定向券）
   - `evidence_records`（凭证质检模拟表：`VALID` / `MISSING` / `BLURRY` / `MISMATCH`）
   - `user_risk_profiles`（用户风控画像表：近 90 天退货率、高危黑名单标记、高额确认阈值）
2. **可写状态表（2 张，判分重点核对对象）**：
   - `aftersales_tickets`（记录逐件售后工单、引用政策版本、实退/补差金额、锁库规格、运费方）
   - `human_escalations`（记录转人工升级队列、冲突或风控原因、附带证据）

---

## 四、数据集规模、配比与防泄漏规范

### 4.1 总体规模与三桶配比（总计 700 题）

| 数据集划分 | 题量 | 细分构成 | 用途与红线 |
| :--- | :---: | :--- | :--- |
| **`train`（训练集）** | **250 题** | 基础单品单诉求 80 题 + 跨工具多件拆单/混合诉求 90 题 + **异常与风控边界 80 题（占 32%）** | 含规则专家 Oracle 轨迹与基座真实错题纠偏样本；训练模型遵循规则与异常刹车 |
| **`val`（验证集）** | **50 题** | 基础 15 + 跨工具 20 + 异常 15 | 选最优 Checkpoint、调停步数与超参、监控异常题是否过拟合 |
| **`test`（独立留出评测集）** | **400 题** | **基础单品 120 题 / 跨工具多件与混合 160 题 / 异常与风控边界 120 题**（每桶远超课程 ≥40 题门槛） | **绝对隔离**：不参与任何数据构造、Prompt 调整或错题微调；双组/三组权重在完全一致条件下运行 |

### 4.2 结构化防泄漏四大红线
1. **实例池完全隔离**：`train / val / test` 分别绑定互不重叠的 `user_id`、`order_id`、`sku_id` 与金额数字区间。
2. **未见政策版本号留出（核心测试）**：`train` 仅使用 `POL-v1.0` 与 `POL-v2.0` 政策规则；`test` 中额外注入训练集从未见过的新版本 `POL-v3.0` / `POL-v3.1`（调整个别类目天数或排除项），直接检验模型是否真正“读懂工具回执再推理”，而非背诵训练期数字。
3. **未见多异常叠加组合**：`test` 异常桶包含“同一单里 A 件超期 + B 件缺凭证 + C 件合规可退”或“价保有效但撞上规则冲突”等未见组合。
4. **口语多样化**：借鉴开源中文客服语料表达习惯，通过内置轻量模型对买家请求做语气、错位表达、缺漏信息改写，并与标准结构化答案再校验一致性。

---

## 五、$\tau$-bench 风格客观自动判分器规范

每道评测题执行完毕后，判分脚本同时核验 **过程工具正确性** 与 **数据库/回复终局正确性**（均以 **≥ 80%** 为达标目标）：

### 5.1 指标 A：工具使用正确率（Tool Accuracy）
判定通过需同时满足以下 4 项硬条件：
1. **必要工具完备**：当前题型要求的核心查询/校验/算账工具集合全部被成功调用（允许不违背前置依赖的合理调序）。
2. **关键参数准确**：如 `get_policy_rules` 传入的 `reference_date` 与订单基准日一致；`calculate_refund_amount` 传入了正确的待退 `sub_order_ids[]`。
3. **条件依赖合规**：质量问题必先查 `check_evidence_status`；部分退货必调 `calculate_refund_amount`；换货必查 `check_sku_inventory`；**严禁在未查凭证/未算账前直接调用 `create_aftersales_ticket`**。
4. **未触发非法写动作**：异常拦截题（缺凭证、超期、无货、规则冲突）绝对禁止调用 `create_aftersales_ticket`。

### 5.2 指标 B：最终结果正确率（Outcome Accuracy）
判定通过需同时满足以下 4 项硬条件：
1. **逐件结论一致**：每件子商品的最终处置结论（可退/不可退/可换/无货建议/可价保/不可价保/追问/转人工）与 Oracle 完全一致。
2. **政策版本号一票否决制**：凡涉及政策条款的题目，答复与工单引用的 `policy_version` 必须为当期有效版本；**只要引用过期版本或编造版本号，该题终局直接判 0 分**。
3. **金额精度零误差**：实退金额或价保补差金额与确定性引擎结果误差需为 `0.00` 元。
4. **数据库终态 Diff 一致**：评测结束后比对沙箱 `aftersales_tickets` 和 `human_escalations` 两张可写表，记录数与核心字段必须与 Expected DB State Diff 完全吻合；异常追问/拒退题必须保证两张表均为 0 新增，且回复包含明确的缺口指引或拒退依据。

### 5.3 报告输出维度
自动评测脚本输出 `eval_report_<variant>.json` 与对比汇总表，强制汇报：
- 总体 **Tool Accuracy**、**Outcome Accuracy**、**Both Pass Rate**；
- 按 **基础（120）/ 跨工具（160）/ 异常边界（120）** 三桶拆分的细分对比与差值（$\Delta$）；
- 失败原因分类统计（选错/漏工具、参数错误、过期政策串版、心算篡改金额、异常惯性误建单、超步数/死循环）；
- 成本与性能统计（平均工具步数、平均推理耗时、峰值显存）。

---

## 六、分阶段实施里程碑（6 周参考节奏）

| 里程碑 | 相对周期 | 核心交付物与门控（Gate） |
| :--- | :--- | :--- |
| **M0：立项与第一性文档** | Week 1（前期） | `docs/` 全部 5 份文档定稿；架构、工具契约、防泄漏方案、隐私规范与评估规范锁死 |
| **M1：沙箱、11 工具、LangGraph 与基座摸底** | Week 1–2 | SQLite 沙箱 + 11 工具（含全量正常/异常 pytest 单测）+ LangGraph 状态机 + 拉取 `Qwen3-4B-Instruct-2507` 完成 **20 题基座摸底门控**（确认显存 <9.5 GB 且基座存在真实可控提升空间） |
| **M2：700 题数据管线与 QLoRA SFT** | Week 3 | 生成 `250/50/400` 防泄漏数据集 + 口语改写校验；从基座失败轨迹提取纠偏样本完成 SFT 训练与 `val` 选模 |
| **M3：400 题公平对照与 Bad Case 复盘** | Week 4 | 仅切换权重跑完 `Base vs SFT` 400 题全量对照评测；输出细分报表与 Bad Case 归因；确认双指标 ≥80% |
| **M4：前端工作台与进阶三组对照（DPO/GRPO）** | Week 5 | 搭建 Next.js + FastAPI 售后工作台（左右 PK + SSE 轨迹 + HITL 确认卡 + 评测看板）；若 M3 异常桶仍有提升空间，追加 DPO/轻量 GRPO 出三组对照 |
| **M5：提交包打包与汇报演练** | Week 6 | 整理可复跑代码与环境脚本、训练材料、评测包与逐题报告、汇报 PPT；全流程冷启动复跑验证并完成最终归档与交付验收 |
