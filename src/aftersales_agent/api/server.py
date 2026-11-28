"""FastAPI backend exposing SSE agent streams, Base vs SFT PK, HITL resume, and Eval Dashboard APIs."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    LocalQwenChatAdapter,
    load_eval_config,
)
from aftersales_agent.api.presets import build_demo_sandbox, get_demo_presets
from aftersales_agent.eval import CaseSpec, evaluate_run
from aftersales_agent.eval.gate20 import build_gate20_sandbox_and_cases
from aftersales_agent.sandbox import SandboxManager
from aftersales_agent.tools import AfterSalesToolset


class ChatStreamRequest(BaseModel):
    user_query: str = Field(..., min_length=1)
    variant: Literal["base", "sft", "aligned"] = "sft"
    sandbox_source: Literal["demo", "test"] = "demo"
    case_id: str | None = None
    interactive_hitl: bool = False


class CompareStreamRequest(BaseModel):
    user_query: str = Field(..., min_length=1)
    left_variant: Literal["base", "sft", "aligned"] = "base"
    right_variant: Literal["base", "sft", "aligned"] = "sft"
    sandbox_source: Literal["demo", "test"] = "demo"
    case_id: str | None = None


class HitlResumeRequest(BaseModel):
    session_id: str
    decision: Literal["approve", "modify", "reject"]
    actions: list[dict[str, Any]] | None = None


class _WorkbenchRuntime:
    """Thread-safe single-GPU model gateway + suspended HITL session store."""

    def __init__(self) -> None:
        self.config = load_eval_config()
        self.adapter = LocalQwenChatAdapter(self.config)
        self.gpu_lock = asyncio.Lock()
        self.hitl_sessions: dict[str, tuple[AfterSalesAgentRunner, SandboxManager]] = {}
        self._case_lookup: dict[str, CaseSpec] | None = None

    def available_variants(self) -> list[str]:
        variants = ["base"]
        for name, path_str in self.config.adapters.items():
            if Path(path_str).exists():
                variants.append(name)
        return variants

    def make_sandbox(self, source: str) -> SandboxManager:
        if source == "test":
            test_db = Path("data/sandbox_test.sqlite")
            if test_db.exists():
                return SandboxManager.from_baseline_file(test_db)
        return build_demo_sandbox()

    def get_case_spec(self, case_id: str | None) -> CaseSpec | None:
        if not case_id:
            return None
        if self._case_lookup is None:
            lookup: dict[str, CaseSpec] = {}
            _, g20_cases = build_gate20_sandbox_and_cases()
            for c in g20_cases:
                lookup[c.case_id] = c
            test_path = Path("data/test_cases.jsonl")
            if test_path.exists():
                for line in test_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    raw["prerequisite_pairs"] = [tuple(p) for p in raw.get("prerequisite_pairs", [])]
                    raw["expected_inventory_checks"] = [
                        tuple(p) for p in raw.get("expected_inventory_checks", [])
                    ]
                    spec = CaseSpec(**raw)
                    lookup[spec.case_id] = spec
            self._case_lookup = lookup
        return self._case_lookup.get(case_id)

    def _run_sync(
        self,
        user_query: str,
        variant: str,
        sandbox_source: str,
        interactive_hitl: bool,
        case_id: str | None,
    ) -> dict[str, Any]:
        sb = self.make_sandbox(sandbox_source)
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        runner = AfterSalesAgentRunner(self.adapter, ts, self.config)
        sid = f"wb_{variant}_{uuid.uuid4().hex[:8]}"
        rec = runner.run(
            user_query=user_query,
            model_variant=variant,
            interactive_hitl=interactive_hitl,
            session_id=sid,
            case_id=case_id,
        )
        if rec["interrupted"]:
            self.hitl_sessions[sid] = (runner, sb)
        else:
            sb.close()

        spec = self.get_case_spec(case_id)
        if spec is not None and not rec["interrupted"]:
            ev = evaluate_run(spec, rec)
            rec["eval_result"] = dataclasses.asdict(ev)
        return rec

    def _resume_sync(
        self,
        session_id: str,
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        pair = self.hitl_sessions.pop(session_id, None)
        if pair is None:
            raise KeyError(f"No suspended HITL session found for session_id={session_id}")
        runner, sb = pair
        try:
            return runner.resume_hitl(session_id=session_id, decision=decision)
        finally:
            sb.close()


def _sse(event: str, data: dict[str, Any]) -> dict[str, str]:
    return {"event": event, "data": json.dumps(data, ensure_ascii=False)}


def create_app() -> FastAPI:
    application = FastAPI(
        title="E-Commerce After-Sales Agent Workbench API",
        version="0.1.0",
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    rt = _WorkbenchRuntime()

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "base_model": rt.config.base_model_dir,
            "available_variants": rt.available_variants(),
            "active_variant": rt.adapter.active_variant,
            "budgets": {
                "max_steps": rt.config.max_steps,
                "max_repeat_same_call": rt.config.max_repeat_same_call,
                "temperature": rt.config.temperature,
            },
            "peak_vram_mb": LocalQwenChatAdapter.get_peak_vram_mb(),
        }

    @application.get("/api/presets")
    async def presets() -> dict[str, Any]:
        return {"presets": get_demo_presets()}

    @application.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest) -> EventSourceResponse:
        if req.variant not in rt.available_variants():
            raise HTTPException(
                status_code=400,
                detail=f"Variant {req.variant!r} not available. Available: {rt.available_variants()}",
            )

        async def event_gen():
            yield _sse("status", {"stage": "running", "variant": req.variant})
            async with rt.gpu_lock:
                rec = await asyncio.to_thread(
                    rt._run_sync,
                    req.user_query,
                    req.variant,
                    req.sandbox_source,
                    req.interactive_hitl,
                    req.case_id,
                )
            for ev in rec.get("trace_events", []):
                yield _sse("trace", {"variant": req.variant, "event": ev})
                await asyncio.sleep(0.03)
            if rec.get("interrupted"):
                yield _sse(
                    "hitl_interrupt",
                    {
                        "session_id": rec["session_id"],
                        "variant": req.variant,
                        "hitl_payload": rec["hitl_payload"],
                        "step_count": rec["step_count"],
                    },
                )
            else:
                yield _sse("done", rec)

        return EventSourceResponse(event_gen())

    @application.post("/api/compare/stream")
    async def compare_stream(req: CompareStreamRequest) -> EventSourceResponse:
        avail = rt.available_variants()
        for v in (req.left_variant, req.right_variant):
            if v not in avail:
                raise HTTPException(status_code=400, detail=f"Variant {v!r} not available ({avail}).")

        async def event_gen():
            for side, variant in (("left", req.left_variant), ("right", req.right_variant)):
                yield _sse("status", {"side": side, "variant": variant, "stage": "running"})
                async with rt.gpu_lock:
                    rec = await asyncio.to_thread(
                        rt._run_sync,
                        req.user_query,
                        variant,
                        req.sandbox_source,
                        False,
                        req.case_id,
                    )
                for ev in rec.get("trace_events", []):
                    yield _sse("trace", {"side": side, "variant": variant, "event": ev})
                    await asyncio.sleep(0.02)
                yield _sse("side_done", {"side": side, "variant": variant, "result": rec})
            yield _sse("all_done", {"status": "completed"})

        return EventSourceResponse(event_gen())

    @application.post("/api/hitl/resume")
    async def hitl_resume(req: HitlResumeRequest) -> dict[str, Any]:
        payload: dict[str, Any] = {"decision": req.decision}
        if req.actions is not None:
            payload["actions"] = req.actions
        try:
            async with rt.gpu_lock:
                return await asyncio.to_thread(rt._resume_sync, req.session_id, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.get("/api/eval/summary")
    async def eval_summary(split: Literal["test", "val"] = "test") -> dict[str, Any]:
        eval_root = Path("outputs/eval")
        variants_data: dict[str, Any] = {}
        for var in ("base", "sft", "aligned"):
            rep_path = eval_root / f"{split}_{var}" / "report.json"
            if rep_path.exists():
                raw = json.loads(rep_path.read_text(encoding="utf-8"))
                variants_data[var] = {
                    "variant": raw["variant"],
                    "summary": raw["summary"],
                    "unseen_pol_v3_summary": raw.get("unseen_pol_v3_summary"),
                    "peak_vram_mb": raw.get("peak_vram_mb"),
                    "total_wall_sec": raw.get("total_wall_sec"),
                }
        return {"split": split, "variants": variants_data}

    @application.get("/api/eval/cases")
    async def eval_cases(
        split: Literal["test", "val"] = "test",
        bucket: str | None = Query(default=None),
        filter_mode: Literal["all", "sft_improved", "sft_failed", "pol_v3"] = "all",
        limit: int = Query(default=50, ge=1, le=400),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        eval_root = Path("outputs/eval")
        base_rep_p = eval_root / f"{split}_base" / "report.json"
        sft_rep_p = eval_root / f"{split}_sft" / "report.json"
        cases_p = Path(f"data/{split}_cases.jsonl")
        if not cases_p.exists():
            return {"total": 0, "items": []}

        cases_list = [
            json.loads(l) for l in cases_p.read_text(encoding="utf-8").splitlines() if l.strip()
        ]
        base_map = (
            {
                r["case_id"]: r
                for r in json.loads(base_rep_p.read_text(encoding="utf-8")).get("per_case", [])
            }
            if base_rep_p.exists()
            else {}
        )
        sft_map = (
            {
                r["case_id"]: r
                for r in json.loads(sft_rep_p.read_text(encoding="utf-8")).get("per_case", [])
            }
            if sft_rep_p.exists()
            else {}
        )

        merged: list[dict[str, Any]] = []
        for c in cases_list:
            cid = c["case_id"]
            b_res = base_map.get(cid)
            s_res = sft_map.get(cid)
            is_v3 = any(v.startswith("POL-v3") for v in c.get("expected_policy_versions", []))
            if bucket and c["bucket"] != bucket:
                continue
            if filter_mode == "pol_v3" and not is_v3:
                continue
            if filter_mode == "sft_improved" and not (
                b_res and s_res and (not b_res["both_pass"]) and s_res["both_pass"]
            ):
                continue
            if filter_mode == "sft_failed" and not (s_res and not s_res["both_pass"]):
                continue
            merged.append(
                {
                    "case_id": cid,
                    "bucket": c["bucket"],
                    "archetype": c.get("metadata", {}).get("archetype"),
                    "user_query": c["user_query"],
                    "expected_policy_versions": c.get("expected_policy_versions", []),
                    "is_unseen_pol_v3": is_v3,
                    "base": b_res,
                    "sft": s_res,
                }
            )

        return {"total": len(merged), "items": merged[offset : offset + limit]}

    @application.get("/api/eval/cases/{case_id}")
    async def eval_case_detail(
        case_id: str,
        split: Literal["test", "val"] = "test",
    ) -> dict[str, Any]:
        cases_p = Path(f"data/{split}_cases.jsonl")
        spec_obj = None
        if cases_p.exists():
            for line in cases_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj["case_id"] == case_id:
                    spec_obj = obj
                    break
        if spec_obj is None:
            raise HTTPException(status_code=404, detail=f"Case {case_id} not found in {split}.")

        traces_by_variant: dict[str, Any] = {}
        eval_root = Path("outputs/eval")
        for var in ("base", "sft", "aligned"):
            tp = eval_root / f"{split}_{var}" / "traces.jsonl"
            if tp.exists():
                for line in tp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("case_id") == case_id:
                        traces_by_variant[var] = rec
                        break

        return {"spec": spec_obj, "traces": traces_by_variant}

    return application


app = create_app()
