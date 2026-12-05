from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.benchmark import BenchmarkRunner
from backend.engine import NeuroRouteEngine
from backend.estimator import ComplexityEstimator
from backend.main import app
from backend.schemas import Attachment, BudgetEnvelope, ModalityType, ModelTier, QueryRequest, RiskLevel
from backend.telemetry import TelemetryStore
from backend.tools import ToolSandbox


def test_estimator_differentiates_easy_rag_tool_and_high_risk():
    est = ComplexityEstimator()

    easy = est.estimate("What is the capital of France?")
    assert easy.recommended_tier == ModelTier.SMALL
    assert easy.risk_level == RiskLevel.LOW
    assert easy.estimation_latency_ms < 50.0

    tool = est.estimate("Calculate the compound interest on 25000 at 7.5 percent over 12 years.")
    assert tool.needs_tool is True

    rag = est.estimate("According to our Enterprise Security Policy, what is the data retention period?")
    assert rag.needs_rag is True

    high = est.estimate(
        "Analyze drug interactions between warfarin and amiodarone for a patient and review clinical dosage liability."
    )
    assert high.risk_level == RiskLevel.HIGH
    assert high.recommended_tier == ModelTier.LARGE
    assert high.requires_verification is True


def test_tool_sandbox_exact_math_and_stats():
    sandbox = ToolSandbox()
    outs, _, verified = sandbox.execute_for_query("Evaluate 3489 * 742 + sqrt(19600) - 18.5")
    assert verified is True
    assert outs[0]["result"] == pytest.approx(2588959.5, rel=1e-5)

    outs_quad, _, verified_quad = sandbox.execute_for_query("Solve 3x^2 - 14x + 8 = 0")
    assert verified_quad is True
    assert 4.0 in outs_quad[0]["result"]["roots"]


def test_engine_early_termination_and_escalation(tmp_path: Path):
    engine = NeuroRouteEngine(telemetry=TelemetryStore(db_path=tmp_path / "test.db"))

    # Easy query should early-terminate on Small model under ~200ms
    easy_res = asyncio.run(
        engine.route_and_execute(
            QueryRequest(query="What is the capital of France?", mode="local_hybrid"),
            simulate_sleep=False,
        )
    )
    assert easy_res.early_terminated is True
    assert len(easy_res.escalations) == 0
    assert easy_res.total_cost_usd < easy_res.fixed_large_baseline_cost_usd
    assert "paris" in easy_res.answer.lower()

    # Force a small-model-first path on a complex policy query via tight latency budget=400ms?
    # Instead, test high-confidence threshold forcing escalation when small model is unsure
    esc_res = asyncio.run(
        engine.route_and_execute(
            QueryRequest(
                query="Explain why Kafka consumer rebalances interact with PostgreSQL locks?",
                budget=BudgetEnvelope(min_confidence=0.90, max_escalations=2),
                mode="local_hybrid",
            ),
            simulate_sleep=False,
        )
    )
    assert len(esc_res.escalations) >= 1 or esc_res.estimate.recommended_tier != ModelTier.SMALL


def test_multimodal_routing_and_benchmark(tmp_path: Path):
    engine = NeuroRouteEngine(telemetry=TelemetryStore(db_path=tmp_path / "bench.db"))
    mm_res = asyncio.run(
        engine.route_and_execute(
            QueryRequest(
                query="Inspect the attached dashboard screenshot.",
                attachments=[
                    Attachment(
                        modality=ModalityType.IMAGE,
                        filename="spike.png",
                        mime_type="image/png",
                        text_hint="checkout-api p99 latency = 940ms",
                    )
                ],
                mode="local_hybrid",
            ),
            simulate_sleep=False,
        )
    )
    assert mm_res.estimate.needs_multimodal is True
    assert any(t.node_type.value == "multimodal" for t in mm_res.traces)

    runner = BenchmarkRunner(engine)
    report = asyncio.run(runner.run(mode="local_hybrid", optimize_after=True))
    assert report.total_cases == 20
    assert report.cost_reduction_vs_fixed_large_pct > 30.0
    assert report.latency_reduction_vs_fixed_large_pct > 25.0
    assert report.accuracy_delta_vs_fixed_small_pct > 15.0

    opt_state = engine.optimizer.get_state()
    assert opt_state.total_observations == 21
    assert len(opt_state.optimization_history) >= 1


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    route_resp = client.post("/api/route", json={"query": "What is the capital of France?", "mode": "local_hybrid"})
    assert route_resp.status_code == 200
    data = route_resp.json()
    assert "dag" in data and "confidence" in data and "traces" in data

    bench_resp = client.post("/api/benchmark?mode=local_hybrid")
    assert bench_resp.status_code == 200
    bdata = bench_resp.json()
    assert bdata["cost_reduction_vs_fixed_large_pct"] > 30.0


def test_api_rejects_oversized_inputs_and_trace_limits():
    client = TestClient(app)

    oversized_query = client.post("/api/route", json={"query": "x" * 12_001})
    too_many_attachments = client.post(
        "/api/route",
        json={"query": "check attachments", "attachments": [{"modality": "text", "filename": "a"}] * 6},
    )
    oversized_document = client.post(
        "/api/rag/docs",
        json={"title": "Oversized document", "content": "x" * 20_001},
    )
    unbounded_traces = client.get("/api/traces?limit=1000000")

    assert oversized_query.status_code == 422
    assert too_many_attachments.status_code == 422
    assert oversized_document.status_code == 422
    assert unbounded_traces.status_code == 422


def test_cors_allows_local_frontend_but_rejects_untrusted_origin():
    client = TestClient(app)
    allowed = client.options(
        "/api/route",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    rejected = client.options(
        "/api/route",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert rejected.status_code == 400
    assert "access-control-allow-origin" not in rejected.headers
