from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .schemas import RouteResult


class TelemetryStore:
    """SQLite telemetry log storing every routed inference trace and savings metrics."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        base = Path(db_path) if db_path else Path(__file__).resolve().parent.parent / "neuroroute_telemetry.db"
        self.db_path = str(base)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_traces (
                    request_id TEXT PRIMARY KEY,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    query TEXT NOT NULL,
                    pathway_label TEXT NOT NULL,
                    complexity_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    escalated INTEGER NOT NULL,
                    early_terminated INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_usd REAL NOT NULL,
                    baseline_cost_usd REAL NOT NULL,
                    baseline_latency_ms REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def record(self, result: RouteResult) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO inference_traces (
                    request_id, query, pathway_label, complexity_score, risk_level,
                    confidence, escalated, early_terminated, latency_ms, cost_usd,
                    baseline_cost_usd, baseline_latency_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.request_id,
                    result.query,
                    result.pathway_label,
                    result.estimate.complexity_score,
                    result.estimate.risk_level.value,
                    result.confidence.overall,
                    1 if result.escalations else 0,
                    1 if result.early_terminated else 0,
                    result.total_latency_ms,
                    result.total_cost_usd,
                    result.fixed_large_baseline_cost_usd,
                    result.fixed_large_baseline_latency_ms,
                    result.model_dump_json(),
                ),
            )
            conn.commit()

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """
                SELECT request_id, created_at, query, pathway_label, complexity_score,
                       risk_level, confidence, escalated, early_terminated,
                       latency_ms, cost_usd, baseline_cost_usd, baseline_latency_ms
                FROM inference_traces
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def aggregate_metrics(self) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) as total_requests,
                    COALESCE(AVG(latency_ms), 0) as avg_latency_ms,
                    COALESCE(SUM(cost_usd), 0) as total_cost_usd,
                    COALESCE(SUM(baseline_cost_usd), 0) as total_baseline_cost_usd,
                    COALESCE(AVG(baseline_latency_ms), 0) as avg_baseline_latency_ms,
                    COALESCE(AVG(confidence), 0) as avg_confidence,
                    COALESCE(SUM(escalated), 0) as total_escalations,
                    COALESCE(SUM(early_terminated), 0) as total_early_terminations
                FROM inference_traces
                """
            ).fetchone()
        total = int(row[0] or 0)
        tot_cost = float(row[2] or 0.0)
        base_cost = float(row[3] or 0.0)
        avg_lat = float(row[1] or 0.0)
        base_lat = float(row[4] or 0.0)
        return {
            "total_requests": total,
            "avg_latency_ms": round(avg_lat, 2),
            "total_cost_usd": round(tot_cost, 6),
            "total_baseline_cost_usd": round(base_cost, 6),
            "cumulative_cost_savings_pct": round(((base_cost - tot_cost) / base_cost) * 100.0, 2) if base_cost > 0 else 0.0,
            "avg_latency_savings_pct": round(((base_lat - avg_lat) / base_lat) * 100.0, 2) if base_lat > 0 else 0.0,
            "avg_confidence": round(float(row[5] or 0.0), 3),
            "escalation_rate_pct": round((int(row[6] or 0) / total) * 100.0, 2) if total > 0 else 0.0,
            "early_termination_rate_pct": round((int(row[7] or 0) / total) * 100.0, 2) if total > 0 else 0.0,
        }
