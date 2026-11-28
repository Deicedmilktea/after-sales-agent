"""Resettable SQLite sandbox manager with snapshot cloning and writable-table diffing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .schema import init_schema


class SandboxManager:
    """Manages an isolated, resettable SQLite sandbox connection.

    Supports both in-memory DBs (cloned from a baseline file or SQL dump) and
    file-backed DBs, guaranteeing that Base vs Fine-tuned evaluations start from
    identical world state.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        init_schema(self.conn)
        self._baseline_dump: str | None = None

    @classmethod
    def from_baseline_file(cls, baseline_path: str | Path) -> SandboxManager:
        """Load a read-only baseline SQLite file into a fresh in-memory sandbox."""
        src = sqlite3.connect(str(baseline_path))
        mgr = cls(":memory:")
        src.backup(mgr.conn)
        src.close()
        mgr.conn.row_factory = sqlite3.Row
        mgr.save_baseline_snapshot()
        return mgr

    def save_to_file(self, target_path: str | Path) -> Path:
        """Persist current database state to a SQLite snapshot file."""
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.unlink()
        dst = sqlite3.connect(str(target))
        self.conn.backup(dst)
        dst.close()
        return target

    def save_baseline_snapshot(self) -> None:
        """Capture an in-memory SQL dump of the current state for instant reset()."""
        self._baseline_dump = "\n".join(self.conn.iterdump())

    def reset(self) -> None:
        """Reset the sandbox back to the captured baseline snapshot."""
        if self._baseline_dump is None:
            raise RuntimeError("No baseline snapshot saved. Call save_baseline_snapshot() first.")
        self.conn.close()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(self._baseline_dump)
        self.conn.commit()

    def clone(self) -> SandboxManager:
        """Create an independent in-memory copy of the current sandbox."""
        cloned = SandboxManager(":memory:")
        self.conn.backup(cloned.conn)
        cloned.conn.row_factory = sqlite3.Row
        cloned._baseline_dump = self._baseline_dump
        return cloned

    def close(self) -> None:
        self.conn.close()

    def fetch_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None

    def fetch_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_writable_state(self) -> dict[str, list[dict[str, Any]]]:
        """Return canonical contents of the 2 writable tables for tau-bench DB diff."""
        tickets_raw = self.fetch_all(
            "SELECT ticket_id, order_id, status, actions_json, locked_skus_json, "
            "total_refund_or_diff FROM aftersales_tickets ORDER BY ticket_id"
        )
        tickets = []
        for row in tickets_raw:
            tickets.append(
                {
                    "ticket_id": row["ticket_id"],
                    "order_id": row["order_id"],
                    "status": row["status"],
                    "actions": json.loads(row["actions_json"]),
                    "locked_skus": json.loads(row["locked_skus_json"]),
                    "total_refund_or_diff": round(float(row["total_refund_or_diff"]), 2),
                }
            )

        escalations_raw = self.fetch_all(
            "SELECT escalation_id, order_id, sub_order_ids_json, queue, "
            "escalation_reason, conflict_evidence, status "
            "FROM human_escalations ORDER BY escalation_id"
        )
        escalations = []
        for row in escalations_raw:
            escalations.append(
                {
                    "escalation_id": row["escalation_id"],
                    "order_id": row["order_id"],
                    "sub_order_ids": json.loads(row["sub_order_ids_json"]),
                    "queue": row["queue"],
                    "escalation_reason": row["escalation_reason"],
                    "conflict_evidence": row["conflict_evidence"],
                    "status": row["status"],
                }
            )

        return {
            "aftersales_tickets": tickets,
            "human_escalations": escalations,
        }
