export interface HealthInfo {
  status: string;
  base_model: string;
  available_variants: string[];
  active_variant: string;
  budgets: {
    max_steps: number;
    max_repeat_same_call: number;
    temperature: number;
  };
  peak_vram_mb: number;
}

export interface PresetItem {
  id: string;
  title: string;
  category: string;
  sandbox_source: "demo" | "test";
  case_id: string | null;
  interactive_hitl: boolean;
  badge: string;
  user_query: string;
  highlight: string;
}

export interface TraceEvent {
  step: number;
  node: string;
  model_variant?: string;
  content?: string;
  tool_calls?: Array<{ function: { name: string; arguments: Record<string, unknown> } }>;
  tool_name?: string;
  arguments?: Record<string, unknown>;
  result?: Record<string, unknown>;
  policy_version?: string | null;
  latency_ms?: number;
  terminated_reason?: string;
}

export interface RunResult {
  session_id: string;
  case_id?: string | null;
  model_variant: string;
  interrupted: boolean;
  hitl_payload?: Record<string, unknown> | null;
  terminated_reason: string;
  final_response: string;
  step_count: number;
  total_llm_latency_ms: number;
  trace_events: TraceEvent[];
  db_state: {
    aftersales_tickets: Array<Record<string, unknown>>;
    human_escalations: Array<Record<string, unknown>>;
  };
  eval_result?: {
    tool_pass: boolean;
    outcome_pass: boolean;
    both_pass: boolean;
    failure_tags: string[];
    details: {
      tool_errors: string[];
      outcome_errors: string[];
      cited_policy_versions: string[];
    };
  };
}

export function getDirectApiBase(): string {
  if (process.env.NEXT_PUBLIC_API_BASE) {
    return process.env.NEXT_PUBLIC_API_BASE.replace(/\/$/, "");
  }
  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    if (host === "localhost" || host === "127.0.0.1") {
      return "http://127.0.0.1:8000";
    }
    return `${window.location.protocol}//${host}:8000`;
  }
  return "http://127.0.0.1:8000";
}

export async function consumeSSE(
  url: string,
  body: Record<string, unknown>,
  onEvent: (eventName: string, data: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  // Connect directly to FastAPI for SSE so Next.js rewrites() cannot buffer the stream until close.
  const targetUrl = url.startsWith("http") ? url : `${getDirectApiBase()}${url}`;
  const res = await fetch(targetUrl, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    cache: "no-store",
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let currentEvent = "message";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith("event:")) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        const raw = line.slice(5).trim();
        if (!raw) continue;
        try {
          onEvent(currentEvent, JSON.parse(raw));
        } catch {
          // ignore non-json heartbeat
        }
      } else if (line === "") {
        currentEvent = "message";
      }
    }
  }
}
