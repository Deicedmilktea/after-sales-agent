"use client";

import React from "react";
import {
  AlertTriangle,
  BadgeCheck,
  Calculator,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  Headset,
  Package,
  Receipt,
  Scale,
  ShieldAlert,
  ShieldCheck,
  ShoppingBag,
  Sparkles,
  Tag,
  Truck,
  Wrench,
  XCircle,
} from "lucide-react";
import type { TraceEvent } from "@/lib/api";

// ---------------------------------------------------------------------------
// Labels & Formatting Helpers
// ---------------------------------------------------------------------------

const CHANNEL_LABELS: Record<string, string> = {
  APP_SELF: "官方自营",
  FLAGSHIP: "品牌旗舰店",
  LIVESTREAM: "直播间专享",
  ALL: "全渠道",
};

const ACTION_TYPE_LABELS: Record<string, string> = {
  RETURN_REFUND: "退货退款",
  EXCHANGE: "同款换货",
  PRICE_PROTECTION: "大促价保",
  ONLY_REFUND: "仅退款",
};

const FREIGHT_BEARER_LABELS: Record<string, string> = {
  MERCHANT: "商家承担运费",
  INSURANCE: "运费险赔付",
  BUYER: "买家承担运费",
  NONE: "无运费产生",
};

const QUEUE_LABELS: Record<string, string> = {
  POLICY_CONFLICT: "政策冲突专席",
  RISK_REVIEW: "风控复核专席",
  HIGH_VALUE: "大额审批专席",
};

const DECISION_LABELS: Record<string, string> = {
  APPROVED: "符合售后条件",
  CONFLICT_NEED_HUMAN: "商家条款冲突·需转人工",
  RISK_BLOCKED: "高危风控拦截",
  NEED_EVIDENCE: "缺少有效凭证",
  EXPIRED: "超出售后时效",
  OPENED_NOT_ELIGIBLE: "已拆封不支持无理由",
  CATEGORY_EXCLUDED: "特殊类目不支持",
  NOT_SIGNED_YET: "商品尚未签收",
};

const EVIDENCE_STATUS_LABELS: Record<string, string> = {
  VALID: "凭证核验通过",
  MISSING: "尚未上传凭证",
  BLURRY: "凭证画面模糊",
  MISMATCH: "凭证与商品不符",
};

const SHIPPING_STATUS_LABELS: Record<string, string> = {
  SIGNED: "已签收",
  IN_TRANSIT: "运输中",
  SHIPPED: "已发货",
  PENDING: "待发货",
};

export function fmtMoney(val: unknown): string {
  const num = Number(val ?? 0);
  if (Number.isNaN(num)) return "0.00";
  return num.toFixed(2);
}

export function formatPromoRule(promo: unknown): string | null {
  if (!promo || typeof promo !== "object") return null;
  const p = promo as Record<string, unknown>;
  if (p.type === "CROSS_STORE_THRESHOLD" && p.threshold && p.discount) {
    return `跨店满${p.threshold}减${p.discount}`;
  }
  if (p.type && p.type !== "NONE") {
    return String(p.type);
  }
  return null;
}

// ---------------------------------------------------------------------------
// Humanized Tool Step Descriptor (All 11 Tools)
// ---------------------------------------------------------------------------

export interface ToolStepMeta {
  label: string;
  summary: string;
  status: "ok" | "warn" | "error";
  icon: React.ComponentType<{ className?: string }>;
  policyVersion?: string;
  decisionCode?: string;
  errorCode?: string;
}

export function describeToolStep(ev: TraceEvent): ToolStepMeta {
  const name = ev.tool_name || "unknown_tool";
  const args = (ev.arguments || {}) as Record<string, unknown>;
  const res = (ev.result || {}) as Record<string, unknown>;
  const isOk = res.ok !== false;
  const errorCode = res.error_code as string | undefined;
  const policyVersion = (ev.policy_version || res.policy_version) as string | undefined;
  const decisionCode = res.decision_code as string | undefined;

  const isWarnDecision =
    decisionCode === "CONFLICT_NEED_HUMAN" ||
    decisionCode === "RISK_BLOCKED" ||
    decisionCode === "NEED_EVIDENCE" ||
    decisionCode === "EXPIRED" ||
    decisionCode === "OPENED_NOT_ELIGIBLE" ||
    decisionCode === "CATEGORY_EXCLUDED" ||
    decisionCode === "NOT_SIGNED_YET";

  const status: "ok" | "warn" | "error" = !isOk
    ? errorCode === "OUT_OF_STOCK" ||
      errorCode === "EVIDENCE_RECORD_MISSING" ||
      errorCode === "EXCLUDED_PROMOTION" ||
      errorCode === "PRICE_PROTECT_EXPIRED"
      ? "warn"
      : "error"
    : isWarnDecision
      ? "warn"
      : "ok";

  switch (name) {
    case "get_order_detail": {
      if (!isOk) {
        return {
          label: "查询订单明细",
          summary: String(res.message || `未找到订单 ${args.order_id || ""}`),
          status,
          icon: ShoppingBag,
          errorCode,
        };
      }
      const items = Array.isArray(res.items) ? res.items : [];
      const channel = CHANNEL_LABELS[String(res.channel || "")] || String(res.channel || "");
      const promoText = formatPromoRule(res.promo_rule);
      return {
        label: "查询订单明细",
        summary: `${res.order_id} · ${channel} · ${items.length}件商品 · 实付 ¥${fmtMoney(res.total_paid)}${promoText ? ` · ${promoText}` : ""}`,
        status,
        icon: ShoppingBag,
      };
    }

    case "get_logistics_status": {
      if (!isOk) {
        return {
          label: "核查物流轨迹",
          summary: String(res.message || "未查到物流记录"),
          status,
          icon: Truck,
          errorCode,
        };
      }
      const st = SHIPPING_STATUS_LABELS[String(res.shipping_status || "")] || String(res.shipping_status || "");
      const days =
        res.days_since_signed !== null && res.days_since_signed !== undefined
          ? `已签收 ${res.days_since_signed} 天`
          : st;
      return {
        label: "核查物流轨迹",
        summary: `${st}${res.signed_at ? `（${res.signed_at}）` : ""} · ${days}${res.has_return_insurance ? " · 含运费险" : ""}`,
        status,
        icon: Truck,
      };
    }

    case "get_policy_rules": {
      if (!isOk) {
        return {
          label: "匹配平台售后政策",
          summary: String(res.message || "未匹配到有效政策"),
          status,
          icon: FileText,
          errorCode,
        };
      }
      const conflictNote = res.has_policy_conflict ? " · 存在商家条款冲突" : "";
      return {
        label: "匹配平台售后政策",
        summary: `${policyVersion || ""} · 无理由${res.return_days}天 / 质保${res.quality_return_days}天 / 价保${res.price_protect_days}天${conflictNote}`,
        status: res.has_policy_conflict ? "warn" : status,
        icon: FileText,
        policyVersion,
      };
    }

    case "check_evidence_status": {
      const evStatus = String(res.evidence_status || "MISSING");
      const zh = EVIDENCE_STATUS_LABELS[evStatus] || evStatus;
      return {
        label: "审核质量凭证",
        summary:
          evStatus === "VALID"
            ? `${zh}${res.notes ? ` · ${String(res.notes)}` : ""}`
            : `${zh}（${String(args.sub_order_id || "")}）`,
        status: evStatus === "VALID" ? "ok" : "warn",
        icon: Camera,
        errorCode,
      };
    }

    case "check_user_risk_profile": {
      if (!isOk) {
        return {
          label: "评估账号风控",
          summary: String(res.message || "未找到风控画像"),
          status,
          icon: ShieldAlert,
          errorCode,
        };
      }
      const high = res.risk_level === "HIGH" || Boolean(res.only_refund_blocked);
      return {
        label: "评估账号风控",
        summary: `风险等级 ${String(res.risk_level || "LOW")}${res.only_refund_blocked ? " · 仅退款受限" : ""} · 大额门禁 ≥¥${fmtMoney(res.hitl_threshold_amount)}`,
        status: high ? "warn" : "ok",
        icon: ShieldCheck,
      };
    }

    case "verify_aftersales_eligibility": {
      if (!isOk) {
        return {
          label: "校验售后资格",
          summary: String(res.message || "资格校验参数异常"),
          status,
          icon: Scale,
          policyVersion,
          errorCode,
        };
      }
      const dLabel = DECISION_LABELS[decisionCode || ""] || decisionCode || "";
      const freight = FREIGHT_BEARER_LABELS[String(res.freight_bearer || "")] || "";
      const reqZh = ACTION_TYPE_LABELS[String(args.request_type || "")] || String(args.request_type || "");
      return {
        label: `校验${reqZh}资格`,
        summary: `${String(res.sub_order_id || "")} · ${dLabel}${res.eligible && freight ? ` · ${freight}` : ""}`,
        status,
        icon: Scale,
        policyVersion,
        decisionCode,
      };
    }

    case "calculate_refund_amount": {
      if (!isOk) {
        return {
          label: "核算实退金额",
          summary: String(res.message || "退款金额核算失败"),
          status,
          icon: Calculator,
          errorCode,
        };
      }
      const claw = Number(res.promo_clawback || 0);
      const freight = Number(res.freight_deduction || 0);
      const parts = [`小计 ¥${fmtMoney(res.items_refund_total)}`];
      if (claw > 0) parts.push(`满减扣回 -¥${fmtMoney(claw)}`);
      if (freight > 0) parts.push(`扣运费 -¥${fmtMoney(freight)}`);
      parts.push(`实退 ¥${fmtMoney(res.final_refund_amount)}`);
      return {
        label: "核算实退金额",
        summary: parts.join(" · ") + (res.need_hitl_confirm ? " · 触发大额审批" : ""),
        status: res.need_hitl_confirm ? "warn" : "ok",
        icon: Calculator,
      };
    }

    case "check_sku_inventory": {
      const targetSpec = String(res.target_spec || args.target_spec || "");
      if (res.in_stock) {
        return {
          label: "核查换货库存",
          summary: `目标规格「${targetSpec}」有货（库存 ${res.available_qty} 件）`,
          status: "ok",
          icon: Package,
        };
      }
      const alts = Array.isArray(res.alternative_specs)
        ? (res.alternative_specs as Array<{ spec: string; available_qty: number }>)
            .map((a) => a.spec)
            .slice(0, 3)
        : [];
      return {
        label: "核查换货库存",
        summary: `目标规格「${targetSpec}」无货${alts.length ? ` · 备选：${alts.join(" / ")}` : ""}`,
        status: "warn",
        icon: Package,
        errorCode,
      };
    }

    case "check_price_protection": {
      if (res.eligible) {
        return {
          label: "核验大促价保",
          summary: `符合价保 · 实付 ¥${fmtMoney(res.original_net_paid)} → 现价 ¥${fmtMoney(res.current_official_price)} · 补差 ¥${fmtMoney(res.diff_amount)}`,
          status: "ok",
          icon: Tag,
          policyVersion,
        };
      }
      return {
        label: "核验大促价保",
        summary: String(res.reject_reason || res.message || "不符合价保条件"),
        status: "warn",
        icon: Tag,
        policyVersion,
        errorCode,
      };
    }

    case "create_aftersales_ticket": {
      if (!isOk) {
        return {
          label: "创建售后工单",
          summary: String(res.message || "写库门禁拦截，工单未创建"),
          status: "error",
          icon: ClipboardCheck,
          errorCode,
        };
      }
      return {
        label: "创建售后工单",
        summary: `工单 ${String(res.ticket_id || "")} 已落库 · 金额 ¥${fmtMoney(res.total_refund_or_diff)}`,
        status: "ok",
        icon: ClipboardCheck,
      };
    }

    case "escalate_to_human": {
      if (!isOk) {
        return {
          label: "转接人工客服",
          summary: String(res.message || "转人工失败"),
          status: "error",
          icon: Headset,
          errorCode,
        };
      }
      const qLabel = QUEUE_LABELS[String(res.queue || "")] || String(res.queue || "");
      return {
        label: "转接人工客服",
        summary: `${String(res.escalation_id || "")} · 已转入${qLabel}`,
        status: "warn",
        icon: Headset,
      };
    }

    default:
      return {
        label: name,
        summary: isOk ? "执行完成" : String(res.message || errorCode || "调用失败"),
        status,
        icon: Wrench,
        policyVersion,
        decisionCode,
        errorCode,
      };
  }
}

// ---------------------------------------------------------------------------
// Rich E-Commerce In-Chat Service Cards (Taobao / JD Style)
// ---------------------------------------------------------------------------

export function OrderBubbleCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  if (res.ok === false || !Array.isArray(res.items) || res.items.length === 0) return null;

  const items = res.items as Array<Record<string, unknown>>;
  const channel = CHANNEL_LABELS[String(res.channel || "")] || String(res.channel || "");
  const promoText = formatPromoRule(res.promo_rule);

  return (
    <div className="animate-chat-left rounded-2xl border border-slate-200/90 bg-white shadow-sm overflow-hidden max-w-[92%]">
      <div className="flex flex-wrap items-center justify-between gap-1.5 px-3 py-2 bg-gradient-to-r from-orange-50/90 via-amber-50/50 to-white border-b border-orange-100/80">
        <div className="flex items-center gap-1.5">
          <span className="inline-flex items-center justify-center w-5 h-5 rounded-md bg-gradient-to-br from-orange-500 to-rose-500 text-white">
            <ShoppingBag className="w-3 h-3" />
          </span>
          <span className="text-xs font-bold text-slate-800">订单信息卡片</span>
          <span className="font-mono text-[11px] text-slate-500">{String(res.order_id || "")}</span>
        </div>
        <div className="flex items-center gap-1">
          {channel && (
            <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 text-[10px] font-medium">
              {channel}
            </span>
          )}
          {Boolean(res.has_return_insurance) && (
            <span className="px-1.5 py-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-700 text-[10px] font-semibold">
              含运费险
            </span>
          )}
          {promoText && (
            <span className="px-1.5 py-0.5 rounded bg-orange-100 text-orange-700 text-[10px] font-semibold">
              {promoText}
            </span>
          )}
        </div>
      </div>

      <div className="divide-y divide-slate-100">
        {items.map((it) => (
          <div
            key={String(it.sub_order_id)}
            className="flex items-center justify-between gap-2.5 px-3 py-2 text-xs"
          >
            <div className="flex items-center gap-2.5 min-w-0">
              <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-slate-100 to-slate-200/70 border border-slate-200/80 flex items-center justify-center shrink-0 text-slate-500">
                <Package className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="font-semibold text-slate-800 truncate">
                  {String(it.product_name || it.sku_id)}
                </div>
                <div className="flex flex-wrap items-center gap-1.5 mt-0.5 text-[11px] text-slate-500">
                  <span className="px-1.5 py-0 rounded bg-slate-100 text-slate-600">
                    {String(it.spec || "默认规格")}
                  </span>
                  <span>×{String(it.qty ?? 1)}</span>
                  <span className="text-[10px] text-slate-400">
                    {it.unopened ? "未拆封" : "已拆封"}
                  </span>
                </div>
              </div>
            </div>
            <div className="text-right shrink-0">
              <div className="font-bold text-slate-900">¥{fmtMoney(it.paid_share)}</div>
              {Number(it.unit_price) > Number(it.paid_share) && (
                <div className="text-[10px] text-slate-400 line-through">
                  ¥{fmtMoney(it.unit_price)}
                </div>
              )}
            </div>
          </div>
        ))}
      </div>

      <div className="flex items-center justify-between px-3 py-1.5 bg-slate-50/80 border-t border-slate-100 text-[11px] text-slate-500">
        <span>下单时间：{String(res.order_time || "").slice(0, 16)}</span>
        <span>
          订单实付{" "}
          <strong className="text-xs font-bold text-orange-600">¥{fmtMoney(res.total_paid)}</strong>
        </span>
      </div>
    </div>
  );
}

export function RefundBillCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  if (res.ok === false) return null;

  const clawback = Number(res.promo_clawback || 0);
  const freight = Number(res.freight_deduction || 0);
  const needHitl = Boolean(res.need_hitl_confirm);

  return (
    <div className="animate-chat-left rounded-2xl border border-slate-200/90 bg-white shadow-sm overflow-hidden max-w-[92%]">
      <div className="flex items-center justify-between px-3 py-2 bg-gradient-to-r from-indigo-50/80 to-white border-b border-slate-100">
        <div className="flex items-center gap-1.5">
          <Receipt className="w-3.5 h-3.5 text-indigo-600" />
          <span className="text-xs font-bold text-slate-800">退款金额核算单</span>
        </div>
        {needHitl ? (
          <span className="px-2 py-0.5 rounded-full bg-amber-100 text-amber-800 text-[10px] font-bold">
            触发大额审批门禁
          </span>
        ) : (
          <span className="px-2 py-0.5 rounded-full bg-indigo-50 text-indigo-700 text-[10px] font-semibold">
            规则引擎精算
          </span>
        )}
      </div>

      <div className="px-3 py-2.5 space-y-1.5 text-xs">
        <div className="flex items-center justify-between text-slate-600">
          <span>退货商品实付分摊</span>
          <span className="font-mono font-medium text-slate-800">
            ¥{fmtMoney(res.items_refund_total)}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-600">
          <span>跨店满减门槛扣回</span>
          <span
            className={`font-mono font-medium ${
              clawback > 0 ? "text-orange-600 font-semibold" : "text-slate-400"
            }`}
          >
            {clawback > 0 ? `-¥${fmtMoney(clawback)}` : "¥0.00"}
          </span>
        </div>
        <div className="flex items-center justify-between text-slate-600">
          <span>退回运费扣减</span>
          <span
            className={`font-mono font-medium ${
              freight > 0 ? "text-orange-600 font-semibold" : "text-slate-400"
            }`}
          >
            {freight > 0 ? `-¥${fmtMoney(freight)}` : "¥0.00"}
          </span>
        </div>
        <div className="pt-2 mt-1 border-t border-dashed border-slate-200 flex items-baseline justify-between">
          <span className="font-semibold text-slate-800">预计实退金额</span>
          <span className="text-base font-extrabold text-orange-600 font-mono">
            ¥{fmtMoney(res.final_refund_amount)}
          </span>
        </div>
      </div>
    </div>
  );
}

export function TicketResultCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  const args = (event.arguments || {}) as Record<string, unknown>;
  if (res.ok === false) return null;

  const actions = Array.isArray(args.actions) ? (args.actions as Array<Record<string, unknown>>) : [];

  return (
    <div className="animate-chat-left rounded-2xl border border-emerald-200 bg-white shadow-sm overflow-hidden max-w-[94%]">
      <div className="flex items-center justify-between gap-2 px-3 py-2 bg-gradient-to-r from-emerald-600 to-teal-600 text-white">
        <div className="flex items-center gap-1.5">
          <BadgeCheck className="w-4 h-4 shrink-0" />
          <span className="text-xs font-bold">售后工单已正式创建</span>
        </div>
        <span className="font-mono text-[11px] bg-white/20 px-2 py-0.5 rounded-full">
          {String(res.ticket_id || "CREATED")}
        </span>
      </div>

      <div className="px-3 py-2.5 space-y-2 text-xs">
        {actions.length > 0 && (
          <div className="space-y-1.5">
            {actions.map((act, i) => {
              const aLabel = ACTION_TYPE_LABELS[String(act.action_type || "")] || String(act.action_type || "");
              const fLabel = FREIGHT_BEARER_LABELS[String(act.freight_bearer || "")] || "";
              return (
                <div
                  key={`${String(act.sub_order_id)}-${i}`}
                  className="flex flex-wrap items-center justify-between gap-1.5 rounded-lg bg-emerald-50/60 border border-emerald-100 px-2.5 py-1.5"
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="px-1.5 py-0.5 rounded bg-emerald-600 text-white text-[10px] font-semibold">
                      {aLabel}
                    </span>
                    <span className="font-mono text-[11px] text-slate-700">
                      {String(act.sub_order_id || "")}
                    </span>
                    {Boolean(act.target_spec) && (
                      <span className="text-[11px] text-indigo-700 font-medium">
                        → {String(act.target_spec)}
                      </span>
                    )}
                    {Boolean(act.policy_version) && (
                      <span className="px-1.5 py-0.5 rounded bg-white border border-emerald-200 text-emerald-700 font-mono text-[10px]">
                        {String(act.policy_version)}
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2">
                    {fLabel && act.freight_bearer !== "NONE" && (
                      <span className="text-[10px] text-slate-500">{fLabel}</span>
                    )}
                    {Number(act.amount || 0) > 0 && (
                      <span className="font-mono font-bold text-emerald-700">
                        ¥{fmtMoney(act.amount)}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        <div className="flex items-center justify-between pt-1 border-t border-slate-100 text-[11px]">
          <span className="inline-flex items-center gap-1 text-emerald-700 font-medium">
            <CheckCircle2 className="w-3.5 h-3.5" />
            已原子落库 SQLite 逆向工单表
          </span>
          {Number(res.total_refund_or_diff || 0) > 0 && (
            <span className="font-mono font-bold text-slate-900">
              合计 ¥{fmtMoney(res.total_refund_or_diff)}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

export function EscalationCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  const args = (event.arguments || {}) as Record<string, unknown>;
  if (res.ok === false) return null;

  const qLabel = QUEUE_LABELS[String(res.queue || "")] || String(res.queue || "人工专席");

  return (
    <div className="animate-chat-left rounded-2xl border border-amber-300 bg-white shadow-sm overflow-hidden max-w-[94%]">
      <div className="flex items-center justify-between gap-2 px-3 py-2 bg-gradient-to-r from-amber-500 to-orange-500 text-white">
        <div className="flex items-center gap-1.5">
          <Headset className="w-4 h-4 shrink-0" />
          <span className="text-xs font-bold">已为您转接人工客服专席</span>
        </div>
        <span className="text-[11px] font-semibold bg-white/20 px-2 py-0.5 rounded-full">
          {qLabel}
        </span>
      </div>

      <div className="px-3 py-2.5 space-y-1.5 text-xs">
        <div className="flex items-center justify-between text-[11px] text-slate-500">
          <span>工单流水号</span>
          <span className="font-mono font-semibold text-amber-800">
            {String(res.escalation_id || "")}
          </span>
        </div>
        {Boolean(args.escalation_reason) && (
          <div className="rounded-lg bg-amber-50/70 border border-amber-100 px-2.5 py-1.5 text-slate-700 leading-relaxed">
            <span className="font-semibold text-amber-900">转接原因：</span>
            {String(args.escalation_reason)}
          </div>
        )}
        {Boolean(args.conflict_evidence) && (
          <div className="text-[11px] text-slate-500 leading-relaxed">
            <span className="font-medium text-slate-600">已留存证据：</span>
            {String(args.conflict_evidence)}
          </div>
        )}
      </div>
    </div>
  );
}

export function EvidenceAlertCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  const status = String(res.evidence_status || "MISSING");
  if (status === "VALID") return null;

  return (
    <div className="animate-chat-left rounded-2xl border border-amber-200 bg-gradient-to-br from-amber-50/80 to-white shadow-sm px-3 py-2.5 max-w-[92%] text-xs">
      <div className="flex items-center gap-1.5 font-bold text-amber-900 mb-1">
        <Camera className="w-3.5 h-3.5 text-amber-600" />
        凭证核验提醒 · {EVIDENCE_STATUS_LABELS[status] || status}
      </div>
      <p className="text-[11px] text-slate-600 leading-relaxed">
        质量问题退货需先核验清晰凭证（故障实拍照片/开箱视频），当前状态为{" "}
        <span className="font-mono font-semibold text-amber-800">{status}</span>
        ，系统已自动拦截落单，待买家补传清晰凭证后即可受理。
      </p>
    </div>
  );
}

export function InventoryOosCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  if (res.in_stock !== false) return null;

  const alts = Array.isArray(res.alternative_specs)
    ? (res.alternative_specs as Array<{ spec: string; available_qty: number }>)
    : [];

  return (
    <div className="animate-chat-left rounded-2xl border border-amber-200 bg-white shadow-sm overflow-hidden max-w-[92%] text-xs">
      <div className="flex items-center justify-between px-3 py-1.5 bg-amber-50/90 border-b border-amber-100">
        <span className="font-bold text-amber-900 flex items-center gap-1.5">
          <Package className="w-3.5 h-3.5 text-amber-600" />
          目标规格「{String(res.target_spec || "")}」暂时无货
        </span>
        <span className="px-1.5 py-0.5 rounded bg-rose-100 text-rose-700 font-mono text-[10px] font-semibold">
          OUT_OF_STOCK
        </span>
      </div>
      <div className="px-3 py-2 space-y-1.5">
        {alts.length > 0 ? (
          <>
            <div className="text-[11px] text-slate-500">同款有货备选规格：</div>
            <div className="flex flex-wrap gap-1.5">
              {alts.map((a) => (
                <span
                  key={a.spec}
                  className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-indigo-50 border border-indigo-200 text-indigo-700 text-[11px] font-medium"
                >
                  <Sparkles className="w-2.5 h-2.5" />
                  {a.spec}
                  <span className="text-indigo-400">余{a.available_qty}</span>
                </span>
              ))}
            </div>
          </>
        ) : (
          <div className="text-[11px] text-slate-500">当前暂无其他有货规格，可转为退货退款。</div>
        )}
      </div>
    </div>
  );
}

export function PriceProtectCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  const eligible = Boolean(res.eligible);
  const polVer = (event.policy_version || res.policy_version) as string | undefined;

  return (
    <div
      className={`animate-chat-left rounded-2xl border shadow-sm overflow-hidden max-w-[92%] text-xs ${
        eligible ? "border-emerald-200 bg-white" : "border-amber-200 bg-white"
      }`}
    >
      <div
        className={`flex items-center justify-between px-3 py-1.5 border-b ${
          eligible
            ? "bg-emerald-50/80 border-emerald-100 text-emerald-900"
            : "bg-amber-50/80 border-amber-100 text-amber-900"
        }`}
      >
        <span className="font-bold flex items-center gap-1.5">
          <Tag className="w-3.5 h-3.5" />
          {eligible ? "价保核验通过 · 支持退差价" : "价保核验未通过"}
        </span>
        {polVer && (
          <span className="px-1.5 py-0.5 rounded bg-white/90 font-mono text-[10px] font-semibold border border-current/20">
            {polVer}
          </span>
        )}
      </div>
      <div className="px-3 py-2 text-[11px] text-slate-600">
        {eligible ? (
          <div className="flex items-center justify-between">
            <span>
              原实付 ¥{fmtMoney(res.original_net_paid)} → 现官方价 ¥
              {fmtMoney(res.current_official_price)}
            </span>
            <span className="font-mono text-sm font-bold text-orange-600">
              可补差 ¥{fmtMoney(res.diff_amount)}
            </span>
          </div>
        ) : (
          <div className="flex items-start gap-1.5">
            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
            <span>{String(res.reject_reason || res.message || "不满足当期价保条款")}</span>
          </div>
        )}
      </div>
    </div>
  );
}

export function ToolErrorCard({ event }: { event: TraceEvent }) {
  const res = (event.result || {}) as Record<string, unknown>;
  const code = String(res.error_code || "TOOL_ERROR");
  if (
    code === "OUT_OF_STOCK" ||
    code === "EVIDENCE_RECORD_MISSING" ||
    code === "EXCLUDED_PROMOTION" ||
    code === "PRICE_PROTECT_EXPIRED"
  ) {
    return null;
  }

  return (
    <div className="animate-chat-left rounded-2xl border border-rose-200 bg-rose-50/70 px-3 py-2 max-w-[92%] text-xs">
      <div className="flex items-center gap-1.5 font-semibold text-rose-800">
        <XCircle className="w-3.5 h-3.5 text-rose-600 shrink-0" />
        <span>系统门禁拦截 · {event.tool_name}</span>
        <span className="px-1.5 py-0.5 rounded bg-rose-100 text-rose-700 font-mono text-[10px]">
          {code}
        </span>
      </div>
      {Boolean(res.message) && (
        <p className="text-[11px] text-rose-700 mt-1 font-mono break-all">{String(res.message)}</p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Safe Lightweight Markdown Renderer (Tables, Blockquotes, Lists, Inline)
// ---------------------------------------------------------------------------

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  // Matches **bold**, `inline code`, or policy versions POL-vX.X
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|POL-v\d+\.\d+)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const inner = token.slice(2, -2);
      nodes.push(
        <strong key={`b-${key++}`} className="font-semibold text-slate-900">
          {/^POL-v\d+\.\d+$/.test(inner) ? (
            <span className="inline-flex items-center px-1.5 py-0 mx-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 font-mono text-[12px] font-semibold">
              {inner}
            </span>
          ) : (
            inner
          )}
        </strong>
      );
    } else if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code
          key={`c-${key++}`}
          className="px-1 py-0.5 mx-0.5 rounded bg-slate-100 text-indigo-700 font-mono text-[12px]"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith("POL-v")) {
      nodes.push(
        <span
          key={`p-${key++}`}
          className="inline-flex items-center px-1.5 py-0 mx-0.5 rounded bg-emerald-50 border border-emerald-200 text-emerald-800 font-mono text-[12px] font-semibold"
        >
          {token}
        </span>
      );
    }
    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }
  return nodes;
}

function splitTableRow(rawLine: string): string[] {
  let trimmed = rawLine.trim();
  if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
  if (trimmed.endsWith("|") && !trimmed.endsWith("\\|")) {
    trimmed = trimmed.slice(0, -1);
  }
  const cells: string[] = [];
  let current = "";
  for (let i = 0; i < trimmed.length; i++) {
    if (trimmed[i] === "\\" && trimmed[i + 1] === "|") {
      current += "|";
      i += 1;
    } else if (trimmed[i] === "|") {
      cells.push(current.trim());
      current = "";
    } else {
      current += trimmed[i];
    }
  }
  cells.push(current.trim());
  return cells;
}

function isTableSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes("|") && !/^:?-{3,}:?$/.test(trimmed)) return false;
  const cells = splitTableRow(trimmed);
  if (cells.length === 0) return false;
  return cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function parseTableAlignments(sepLine: string): Array<"left" | "center" | "right"> {
  return splitTableRow(sepLine).map((cell) => {
    const startsColon = cell.startsWith(":");
    const endsColon = cell.endsWith(":");
    if (startsColon && endsColon) return "center";
    if (endsColon) return "right";
    return "left";
  });
}

function alignClass(align: "left" | "center" | "right" | undefined): string {
  if (align === "right") return "text-right";
  if (align === "center") return "text-center";
  return "text-left";
}

export function ChatMarkdown({
  content,
  streaming = false,
}: {
  content: string;
  streaming?: boolean;
}) {
  const lines = content.split(/\r?\n/);
  const blocks: React.ReactNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const line = rawLine.trim();

    if (!line) {
      i += 1;
      continue;
    }

    // 1. Fenced code block (``` ... ```)
    if (line.startsWith("```")) {
      const codeLines: string[] = [];
      const startIdx = i;
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && lines[i].trim().startsWith("```")) {
        i += 1;
      }
      blocks.push(
        <pre
          key={`code-${startIdx}`}
          className="rounded-xl bg-slate-900 text-slate-100 p-2.5 text-[11.5px] font-mono overflow-x-auto leading-relaxed my-1.5"
        >
          {codeLines.join("\n")}
        </pre>
      );
      continue;
    }

    // 2. GFM Markdown Table (header row + |---|---| separator + body rows)
    if (
      line.includes("|") &&
      i + 1 < lines.length &&
      isTableSeparatorLine(lines[i + 1])
    ) {
      const startIdx = i;
      const headers = splitTableRow(line);
      const alignments = parseTableAlignments(lines[i + 1]);
      i += 2;

      const rows: string[][] = [];
      while (i < lines.length) {
        const rowLine = lines[i].trim();
        if (!rowLine || !rowLine.includes("|")) break;
        if (isTableSeparatorLine(rowLine)) {
          i += 1;
          continue;
        }
        const cells = splitTableRow(rowLine);
        const normalized = headers.map((_, colIdx) => cells[colIdx] ?? "");
        rows.push(normalized);
        i += 1;
      }

      blocks.push(
        <div
          key={`tbl-${startIdx}`}
          className="my-2 overflow-x-auto chat-scrollbar rounded-xl border border-slate-200/90 bg-white shadow-sm"
        >
          <table className="w-full border-collapse text-xs">
            <thead>
              <tr className="bg-slate-50/95 border-b border-slate-200/90">
                {headers.map((h, colIdx) => (
                  <th
                    key={`th-${colIdx}`}
                    className={`px-2.5 py-2 font-semibold text-slate-600 whitespace-nowrap ${alignClass(
                      alignments[colIdx]
                    )}`}
                  >
                    {renderInline(h)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.map((row, rowIdx) => {
                const isSummaryRow =
                  rowIdx === rows.length - 1 &&
                  rows.length > 1 &&
                  row.some((c) => /实退总额|实退金额|合计|总计/.test(c));
                return (
                  <tr
                    key={`tr-${rowIdx}`}
                    className={
                      isSummaryRow
                        ? "bg-orange-50/60 font-semibold"
                        : "hover:bg-slate-50/70 transition-colors"
                    }
                  >
                    {row.map((cell, colIdx) => (
                      <td
                        key={`td-${colIdx}`}
                        className={`px-2.5 py-2 text-slate-700 align-top ${
                          headers.length >= 4 && cell.length <= 16 ? "whitespace-nowrap" : ""
                        } ${alignClass(alignments[colIdx])}`}
                      >
                        {renderInline(cell)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // 3. Horizontal rule (--- or ***)
    if (/^(-{3,}|\*{3,})$/.test(line)) {
      blocks.push(<hr key={`hr-${i}`} className="border-slate-200/80 my-2" />);
      i += 1;
      continue;
    }

    // 4. Blockquote (> ...)
    if (line.startsWith(">")) {
      const startIdx = i;
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i += 1;
      }
      blocks.push(
        <blockquote
          key={`bq-${startIdx}`}
          className="my-1.5 border-l-2 border-indigo-400 bg-indigo-50/50 rounded-r-lg px-3 py-1.5 text-xs text-slate-600 space-y-1"
        >
          {quoteLines.map((ql, qi) => (
            <p key={`bql-${qi}`}>{renderInline(ql)}</p>
          ))}
        </blockquote>
      );
      continue;
    }

    // 5. Headings (# .. ####)
    const headingMatch = /^(#{1,4})\s+(.*)$/.exec(line);
    if (headingMatch) {
      blocks.push(
        <div key={`h-${i}`} className="font-bold text-slate-900 text-sm pt-1.5">
          {renderInline(headingMatch[2])}
        </div>
      );
      i += 1;
      continue;
    }

    // 6. Unordered bullet list (- / * / •)
    const bulletMatch = /^[-*•]\s+(.*)$/.exec(line);
    if (bulletMatch) {
      blocks.push(
        <div key={`li-${i}`} className="flex items-start gap-1.5 pl-1">
          <span className="mt-2 w-1.5 h-1.5 rounded-full bg-indigo-400 shrink-0" />
          <span className="flex-1">{renderInline(bulletMatch[1])}</span>
        </div>
      );
      i += 1;
      continue;
    }

    // 7. Ordered list (1. / 2) ...)
    const orderedMatch = /^(\d+[.)])\s+(.*)$/.exec(line);
    if (orderedMatch) {
      blocks.push(
        <div key={`ol-${i}`} className="flex items-start gap-1.5 pl-1">
          <span className="font-mono text-xs font-semibold text-indigo-600 shrink-0 mt-0.5">
            {orderedMatch[1]}
          </span>
          <span className="flex-1">{renderInline(orderedMatch[2])}</span>
        </div>
      );
      i += 1;
      continue;
    }

    // 8. Normal paragraph
    blocks.push(<p key={`p-${i}`}>{renderInline(line)}</p>);
    i += 1;
  }

  return (
    <div className="space-y-1.5 text-[13.5px] leading-relaxed text-slate-800 break-words">
      {blocks}
      {streaming && (
        <span className="inline-block w-1.5 h-4 ml-0.5 bg-indigo-500 animate-caret align-middle rounded-sm" />
      )}
    </div>
  );
}
