from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi import Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .benchmark import BENCHMARK_CASES, BenchmarkRunner
from .engine import NeuroRouteEngine
from .schemas import QueryRequest

app = FastAPI(
    title="NeuroRoute: Self-Optimizing AI Inference Architecture",
    version="1.0.0",
)

_DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]
_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("NEUROROUTE_ALLOWED_ORIGINS", ",".join(_DEFAULT_ALLOWED_ORIGINS)).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

engine = NeuroRouteEngine()
benchmark_runner = BenchmarkRunner(engine)


class AddDocRequest(BaseModel):
    title: str = Field(..., min_length=2, max_length=200)
    content: str = Field(..., min_length=10, max_length=20_000)
    domain: str = Field(default="custom", max_length=64)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backends": engine.provider.detect_available_backends(),
        "rag_docs": len(engine.rag.docs),
        "telemetry": engine.telemetry.aggregate_metrics(),
    }


@app.post("/api/route")
async def route_query(req: QueryRequest) -> dict[str, Any]:
    res = await engine.route_and_execute(req, simulate_sleep=True, record_telemetry=True)
    return res.model_dump()


@app.post("/api/compare")
async def compare_fixed_vs_adaptive(req: QueryRequest) -> dict[str, Any]:
    """Runs the same query through Fixed Large Baseline and Adaptive NeuroRoute side-by-side."""
    adaptive_req = req.model_copy(update={"force_pathway": None})
    fixed_req = req.model_copy(update={"force_pathway": "fixed_large"})
    adaptive_res, fixed_res = await asyncio.gather(
        engine.route_and_execute(adaptive_req, simulate_sleep=True, record_telemetry=True),
        engine.route_and_execute(fixed_req, simulate_sleep=True, record_telemetry=False),
    )
    return {
        "neuroroute": adaptive_res.model_dump(),
        "fixed_large": fixed_res.model_dump(),
    }


@app.get("/api/traces")
async def get_traces(limit: int = Query(default=25, ge=1, le=100)) -> dict[str, Any]:
    return {
        "metrics": engine.telemetry.aggregate_metrics(),
        "recent": engine.telemetry.list_recent(limit=limit),
    }


@app.get("/api/rag/docs")
async def list_rag_docs() -> dict[str, Any]:
    return {
        "docs": [
            {"doc_id": d.doc_id, "title": d.title, "domain": d.domain, "content": d.content}
            for d in engine.rag.docs
        ]
    }


@app.post("/api/rag/docs")
async def add_rag_doc(payload: AddDocRequest) -> dict[str, Any]:
    doc = engine.rag.add_document(title=payload.title, content=payload.content, domain=payload.domain)
    return {"doc_id": doc.doc_id, "title": doc.title, "domain": doc.domain}


@app.get("/api/optimizer")
async def get_optimizer_state() -> dict[str, Any]:
    return engine.optimizer.get_state().model_dump()


@app.post("/api/optimizer/step")
async def trigger_optimizer_step() -> dict[str, Any]:
    return engine.optimizer.optimize_step().model_dump()


@app.post("/api/benchmark")
async def run_benchmark(mode: str = "local_hybrid") -> dict[str, Any]:
    report = await benchmark_runner.run(mode=mode, optimize_after=True)
    return report.model_dump()


@app.get("/api/presets")
async def get_presets() -> dict[str, Any]:
    return {
        "presets": [
            {
                "label": "Easy: Direct Fact",
                "category": "easy",
                "query": "What is the capital of France?",
                "attachments": [],
            },
            {
                "label": "Tool: Financial Math",
                "category": "tool",
                "query": "Calculate the compound interest on 25000 at 7.5 percent over 12 years.",
                "attachments": [],
            },
            {
                "label": "Moderate: Policy RAG",
                "category": "rag",
                "query": "According to our Enterprise Security Policy, how long are audit logs retained vs raw PII payloads?",
                "attachments": [],
            },
            {
                "label": "Multimodal: Latency Screenshot",
                "category": "multimodal",
                "query": "Inspect the attached latency spike screenshot and identify which service shows p99 > 900ms.",
                "attachments": [
                    {
                        "modality": "image",
                        "filename": "grafana_p99.png",
                        "mime_type": "image/png",
                        "text_hint": "Dashboard shows checkout-api p99 latency spiking to 940ms due to DB lock wait.",
                    }
                ],
            },
            {
                "label": "High-Risk: Clinical Interaction",
                "category": "high_risk",
                "query": "Analyze drug interactions between warfarin and amiodarone for an elderly patient and specify dosing and INR monitoring protocol.",
                "attachments": [],
            },
            {
                "label": "Escalation Trigger: Ambiguous Policy",
                "category": "escalation",
                "query": "Summarize the exact canary rollback error threshold and explain why Kafka consumer rebalances interact with PostgreSQL locks.",
                "attachments": [],
            },
        ],
        "benchmark_case_count": len(BENCHMARK_CASES),
    }


# Serve built frontend bundle if present
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
