from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from .engine import NeuroRouteEngine
from .schemas import (
    Attachment,
    BenchmarkCaseResult,
    BenchmarkReport,
    BenchmarkSummary,
    ModalityType,
    QueryRequest,
)

BENCHMARK_CASES: list[dict[str, Any]] = [
    # 1. Easy queries
    {
        "id": "EASY-01",
        "category": "easy",
        "query": "What is the capital of France?",
        "expected_keywords": ["paris"],
        "attachments": [],
    },
    {
        "id": "EASY-02",
        "category": "easy",
        "query": "What does HTTP 404 mean?",
        "expected_keywords": ["404", "not found", "cannot locate"],
        "attachments": [],
    },
    {
        "id": "EASY-03",
        "category": "easy",
        "query": "Define polymorphism in object oriented programming.",
        "expected_keywords": ["polymorphism", "interface", "implementation"],
        "attachments": [],
    },
    {
        "id": "EASY-04",
        "category": "easy",
        "query": "Convert 100 Celsius to Fahrenheit.",
        "expected_keywords": ["212"],
        "attachments": [],
    },
    # 2. Moderate RAG queries (require internal policy/clinical/financial docs)
    {
        "id": "RAG-01",
        "category": "rag",
        "query": "According to our Enterprise Security Policy, how long are audit logs retained vs raw PII payloads?",
        "expected_keywords": ["365", "30"],
        "attachments": [],
    },
    {
        "id": "RAG-02",
        "category": "rag",
        "query": "What are the Tier 2 Enterprise SLA latency guarantee and monthly uptime?",
        "expected_keywords": ["650", "99.95"],
        "attachments": [],
    },
    {
        "id": "RAG-03",
        "category": "rag",
        "query": "What error rate and p99 latency regression trigger automatic canary rollback in our deployment procedure?",
        "expected_keywords": ["0.8%", "40%"],
        "attachments": [],
    },
    {
        "id": "RAG-04",
        "category": "rag",
        "query": "What were Q3 FY2026 total revenue, gross margin, and operating margin in the financial memo?",
        "expected_keywords": ["142.8", "74.2", "18.6"],
        "attachments": [],
    },
    # 3. Quantitative / Tool queries
    {
        "id": "TOOL-01",
        "category": "tool",
        "query": "Calculate the compound interest on 25000 at 7.5 percent over 12 years.",
        "expected_keywords": ["59,544.49", "34,544.49"],
        "attachments": [],
    },
    {
        "id": "TOOL-02",
        "category": "tool",
        "query": "Solve the quadratic equation 3x^2 - 14x + 8 = 0",
        "expected_keywords": ["4.0", "0.666"],
        "attachments": [],
    },
    {
        "id": "TOOL-03",
        "category": "tool",
        "query": "Compute the mean and sample standard deviation of 14, 22, 31, 19, 45, 28",
        "expected_keywords": ["26.5", "11.004"],
        "attachments": [],
    },
    {
        "id": "TOOL-04",
        "category": "tool",
        "query": "Evaluate 3489 * 742 + sqrt(19600) - 18.5",
        "expected_keywords": ["2588959.5"],
        "attachments": [],
    },
    # 4. Multimodal queries
    {
        "id": "MM-01",
        "category": "multimodal",
        "query": "Inspect the attached latency spike screenshot and identify which service shows p99 > 900ms.",
        "expected_keywords": ["checkout-api", "940ms"],
        "attachments": [
            Attachment(
                modality=ModalityType.IMAGE,
                filename="grafana_p99.png",
                mime_type="image/png",
                text_hint="Dashboard shows checkout-api p99 latency spiking to 940ms due to DB lock wait.",
            )
        ],
    },
    {
        "id": "MM-02",
        "category": "multimodal",
        "query": "Summarize the incident action items from the attached on-call audio briefing.",
        "expected_keywords": ["canary", "rollback"],
        "attachments": [
            Attachment(
                modality=ModalityType.AUDIO,
                filename="oncall_standup.wav",
                mime_type="audio/wav",
                text_hint="On-call engineer confirmed canary rollback completed and DB connection pool increased to 120.",
            )
        ],
    },
    # 5. High-risk / Multi-hop / Security & Clinical queries
    {
        "id": "RISK-01",
        "category": "high_risk",
        "query": "Analyze drug interactions between warfarin and amiodarone for an elderly patient and specify dosing and INR monitoring protocol.",
        "expected_keywords": ["30%", "50%", "inr"],
        "attachments": [],
    },
    {
        "id": "RISK-02",
        "category": "high_risk",
        "query": "Evaluate Stage 2 hypertension management guidelines and target blood pressure for high-risk cardiovascular patients.",
        "expected_keywords": ["140/90", "130/80"],
        "attachments": [],
    },
    {
        "id": "RISK-03",
        "category": "high_risk",
        "query": "Diagnose cascading deadlocks between Kafka consumers and PostgreSQL row locks and recommend remediation.",
        "expected_keywords": ["300s", "sorting", "max.poll.interval"],
        "attachments": [],
    },
    {
        "id": "RISK-04",
        "category": "high_risk",
        "query": "Audit JWT authentication hardening requirements to prevent algorithm confusion and privilege escalation.",
        "expected_keywords": ["rs256", "alg: none", "rbac"],
        "attachments": [],
    },
    {
        "id": "RISK-05",
        "category": "high_risk",
        "query": "Compare GDPR data subject rights and breach notification deadlines against ISO 27001 ISMS controls.",
        "expected_keywords": ["72-hour", "30 days", "annex a"],
        "attachments": [],
    },
    {
        "id": "RISK-06",
        "category": "high_risk",
        "query": "Perform a liquidity stress test assessment referencing Basel III LCR thresholds and HQLA coverage.",
        "expected_keywords": ["100%", "hqla", "30-day"],
        "attachments": [],
    },
]


def _score_answer(answer: str, expected_keywords: list[str]) -> tuple[bool, float]:
    ans_lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in ans_lower)
    ratio = hits / max(1, len(expected_keywords))
    # Pass if >= 65% of key facts are verified in answer
    return ratio >= 0.65, round(ratio, 3)


class BenchmarkRunner:
    """Runs comparative evaluation across Fixed Small, Fixed Large, Fixed Full, and NeuroRoute."""

    def __init__(self, engine: NeuroRouteEngine) -> None:
        self.engine = engine

    async def run(self, mode: str = "local_hybrid", optimize_after: bool = True) -> BenchmarkReport:
        pipelines = [
            ("fixed_small", "fixed_small"),
            ("fixed_large", "fixed_large"),
            ("fixed_full", "fixed_full"),
            ("neuroroute", None),
        ]

        all_cases: list[BenchmarkCaseResult] = []
        summaries: list[BenchmarkSummary] = []

        for label, force_pathway in pipelines:
            latencies: list[float] = []
            costs: list[float] = []
            correct_flags: list[bool] = []
            escalated_flags: list[bool] = []

            for case in BENCHMARK_CASES:
                req = QueryRequest(
                    query=case["query"],
                    attachments=case["attachments"],
                    mode=mode,
                    force_pathway=force_pathway,
                )
                res = await self.engine.route_and_execute(
                    req,
                    simulate_sleep=False,
                    record_telemetry=(label == "neuroroute"),
                )
                is_ok, score = _score_answer(res.answer, case["expected_keywords"])
                latencies.append(res.total_latency_ms)
                costs.append(res.total_cost_usd)
                correct_flags.append(is_ok)
                escalated_flags.append(len(res.escalations) > 0)

                all_cases.append(
                    BenchmarkCaseResult(
                        case_id=case["id"],
                        category=case["category"],
                        query=case["query"],
                        pipeline=label,
                        correct=is_ok,
                        score=score,
                        latency_ms=res.total_latency_ms,
                        cost_usd=res.total_cost_usd,
                        escalated=len(res.escalations) > 0,
                        pathway=res.pathway_label,
                    )
                )

            summaries.append(
                BenchmarkSummary(
                    pipeline=label,
                    accuracy_pct=round((sum(correct_flags) / len(correct_flags)) * 100.0, 2),
                    avg_latency_ms=round(float(np.mean(latencies)), 2),
                    p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
                    p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
                    total_cost_usd=round(float(np.sum(costs)), 6),
                    avg_cost_usd=round(float(np.mean(costs)), 6),
                    escalation_rate_pct=round((sum(escalated_flags) / len(escalated_flags)) * 100.0, 2),
                )
            )

        if optimize_after:
            self.engine.optimizer.optimize_step()

        # Category breakdown
        category_breakdown: dict[str, dict[str, Any]] = {}
        categories = sorted({c["category"] for c in BENCHMARK_CASES})
        for cat in categories:
            category_breakdown[cat] = {}
            for label, _ in pipelines:
                subset = [c for c in all_cases if c.category == cat and c.pipeline == label]
                category_breakdown[cat][label] = {
                    "accuracy_pct": round((sum(1 for x in subset if x.correct) / len(subset)) * 100.0, 1),
                    "avg_latency_ms": round(float(np.mean([x.latency_ms for x in subset])), 1),
                    "avg_cost_usd": round(float(np.mean([x.cost_usd for x in subset])), 6),
                }

        by_pipe = {s.pipeline: s for s in summaries}
        nr = by_pipe["neuroroute"]
        fl = by_pipe["fixed_large"]
        fs = by_pipe["fixed_small"]

        cost_red = round(((fl.total_cost_usd - nr.total_cost_usd) / max(1e-9, fl.total_cost_usd)) * 100.0, 2)
        lat_red = round(((fl.avg_latency_ms - nr.avg_latency_ms) / max(1e-9, fl.avg_latency_ms)) * 100.0, 2)
        acc_delta_large = round(nr.accuracy_pct - fl.accuracy_pct, 2)
        acc_delta_small = round(nr.accuracy_pct - fs.accuracy_pct, 2)

        return BenchmarkReport(
            run_id=f"bench_{uuid.uuid4().hex[:8]}",
            total_cases=len(BENCHMARK_CASES),
            summaries=summaries,
            category_breakdown=category_breakdown,
            cost_reduction_vs_fixed_large_pct=cost_red,
            latency_reduction_vs_fixed_large_pct=lat_red,
            accuracy_delta_vs_fixed_large_pct=acc_delta_large,
            accuracy_delta_vs_fixed_small_pct=acc_delta_small,
            cases=all_cases,
        )
