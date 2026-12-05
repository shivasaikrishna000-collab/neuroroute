from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ModalityType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"


class ModelTier(str, Enum):
    SMALL = "small"      # Tier 1: ~120ms, ultra-low cost
    MEDIUM = "medium"    # Tier 2: ~450-650ms, balanced
    LARGE = "large"      # Tier 3: ~1.5-2.5s, frontier reasoning


class NodeType(str, Enum):
    ESTIMATOR = "estimator"
    MULTIMODAL = "multimodal"
    RAG = "rag"
    TOOL = "tool"
    MODEL_SMALL = "model_small"
    MODEL_MEDIUM = "model_medium"
    MODEL_LARGE = "model_large"
    VERIFIER = "verifier"


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    ESCALATED = "escalated"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Attachment(BaseModel):
    modality: ModalityType
    filename: str = Field(..., min_length=1, max_length=255)
    mime_type: str = Field(default="application/octet-stream", max_length=128)
    content_base64: Optional[str] = Field(default=None, max_length=8_000_000)
    text_hint: Optional[str] = Field(default=None, max_length=20_000)


class BudgetEnvelope(BaseModel):
    max_cost_usd: float = Field(default=0.05, ge=0.0001, le=10.0)
    max_latency_ms: float = Field(default=5000.0, ge=100.0, le=120_000.0)
    max_escalations: int = Field(default=2, ge=0, le=5)
    min_confidence: Optional[float] = Field(default=None, ge=0.1, le=0.99)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=12_000)
    attachments: list[Attachment] = Field(default_factory=list, max_length=5)
    budget: BudgetEnvelope = Field(default_factory=BudgetEnvelope)
    mode: Literal["auto", "live", "local_hybrid"] = Field(default="auto")
    force_pathway: Optional[Literal["fixed_small", "fixed_large", "fixed_full"]] = Field(
        default=None,
        description="Optional override for A/B testing: fixed_small | fixed_large | fixed_full",
    )


class ComplexitySignals(BaseModel):
    token_count: int
    char_length: int
    has_image: bool = False
    has_audio: bool = False
    has_math_or_code: bool = False
    has_factual_temporal_cue: bool = False
    has_multi_hop_cue: bool = False
    has_high_risk_domain: bool = False
    domain_tags: list[str] = Field(default_factory=list)
    semantic_complexity_prior: float = 0.0


class ComplexityEstimate(BaseModel):
    complexity_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0)
    needs_rag: bool
    needs_tool: bool
    needs_multimodal: bool
    recommended_tier: ModelTier
    requires_verification: bool
    confidence_threshold: float
    estimation_latency_ms: float
    signals: ComplexitySignals
    rationale: list[str] = Field(default_factory=list)


class DAGNode(BaseModel):
    id: str
    node_type: NodeType
    label: str
    depends_on: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)


class DAGEdge(BaseModel):
    source: str
    target: str
    label: Optional[str] = None


class ExecutionDAG(BaseModel):
    dag_id: str
    pathway_name: str
    nodes: list[DAGNode]
    edges: list[DAGEdge]
    allocated_budget: BudgetEnvelope
    expected_latency_ms: float
    expected_cost_usd: float


class NodeTrace(BaseModel):
    node_id: str
    node_type: NodeType
    label: str
    status: NodeStatus
    started_at_ms: float
    duration_ms: float
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    provider_used: str = "internal"
    output_summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConfidenceBreakdown(BaseModel):
    overall: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    logprob_score: float
    grounding_score: float
    tool_verification_score: float
    hedging_penalty: float
    verifier_agreement: Optional[float] = None
    reasons: list[str] = Field(default_factory=list)


class EscalationEvent(BaseModel):
    step: int
    trigger_reason: str
    previous_confidence: float
    action_taken: str
    added_nodes: list[str] = Field(default_factory=list)


class RouteResult(BaseModel):
    request_id: str
    query: str
    answer: str
    mode_used: str
    pathway_label: str
    estimate: ComplexityEstimate
    dag: ExecutionDAG
    traces: list[NodeTrace]
    confidence: ConfidenceBreakdown
    escalations: list[EscalationEvent] = Field(default_factory=list)
    total_latency_ms: float
    total_cost_usd: float
    total_tokens: int
    early_terminated: bool
    fixed_large_baseline_cost_usd: float
    fixed_large_baseline_latency_ms: float
    cost_savings_pct: float
    latency_savings_pct: float
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)


class OptimizerState(BaseModel):
    total_observations: int
    easy_threshold: float
    moderate_threshold: float
    high_risk_threshold: float
    confidence_targets: dict[str, float]
    bandit_weights: dict[str, float]
    average_reward: float
    optimization_history: list[dict[str, Any]] = Field(default_factory=list)


class BenchmarkCaseResult(BaseModel):
    case_id: str
    category: str
    query: str
    pipeline: str
    correct: bool
    score: float
    latency_ms: float
    cost_usd: float
    escalated: bool = False
    pathway: str = ""


class BenchmarkSummary(BaseModel):
    pipeline: str
    accuracy_pct: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    avg_cost_usd: float
    escalation_rate_pct: float


class BenchmarkReport(BaseModel):
    run_id: str
    total_cases: int
    summaries: list[BenchmarkSummary]
    category_breakdown: dict[str, dict[str, Any]]
    cost_reduction_vs_fixed_large_pct: float
    latency_reduction_vs_fixed_large_pct: float
    accuracy_delta_vs_fixed_large_pct: float
    accuracy_delta_vs_fixed_small_pct: float
    cases: list[BenchmarkCaseResult]
