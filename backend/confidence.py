from __future__ import annotations

import re
from typing import Any, Optional

from .schemas import ComplexityEstimate, ConfidenceBreakdown

_HEDGING_RE = re.compile(
    r"\b(not sure|not entirely sure|uncertain|might be|possibly|cannot verify|i think|guess|preliminary)\b",
    re.IGNORECASE,
)


class ConfidenceEstimator:
    """Computes calibrated multi-signal confidence from logprobs, grounding, tools, hedging, and verifier."""

    def evaluate(
        self,
        answer: str,
        logprob_score: float,
        estimate: ComplexityEstimate,
        rag_chunks: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        verifier_result: Optional[dict[str, Any]] = None,
    ) -> ConfidenceBreakdown:
        reasons: list[str] = []

        # 1. Grounding score
        if rag_chunks:
            top_score = max(c.get("score", 0.0) for c in rag_chunks)
            has_citation = any(c["doc_id"] in answer for c in rag_chunks)
            grounding_score = min(1.0, 0.55 + 0.35 * top_score + (0.15 if has_citation else 0.0))
            reasons.append(f"RAG grounding={grounding_score:.2f} (top_sim={top_score:.2f})")
        elif estimate.needs_rag:
            grounding_score = 0.42
            reasons.append("RAG needed but no retrieved evidence present")
        else:
            grounding_score = 0.86

        # 2. Tool verification score
        if tool_outputs and all(t.get("verified") for t in tool_outputs):
            tool_score = 0.96
            reasons.append("Deterministic tool check passed (0.96)")
        elif estimate.needs_tool:
            tool_score = 0.45
            reasons.append("Tool computation expected but missing/unverified")
        else:
            tool_score = 0.85

        # 3. Hedging penalty
        hedges = _HEDGING_RE.findall(answer)
        hedging_penalty = min(0.35, 0.14 * len(hedges))
        if hedging_penalty > 0:
            reasons.append(f"Hedging detected ({len(hedges)} markers, -{hedging_penalty:.2f})")

        # 4. Composite weighted confidence
        verifier_agreement: Optional[float] = None
        if verifier_result is not None:
            verifier_agreement = float(verifier_result["agreement_score"])
            raw = (
                0.30 * logprob_score
                + 0.25 * grounding_score
                + 0.15 * tool_score
                + 0.30 * verifier_agreement
                - hedging_penalty
            )
            reasons.append(f"Verifier agreement={verifier_agreement:.2f}")
        else:
            raw = (
                0.45 * logprob_score
                + 0.32 * grounding_score
                + 0.23 * tool_score
                - hedging_penalty
            )

        overall = max(0.05, min(0.99, round(raw, 3)))
        threshold = estimate.confidence_threshold
        passed = overall >= threshold

        return ConfidenceBreakdown(
            overall=overall,
            threshold=threshold,
            passed=passed,
            logprob_score=round(logprob_score, 3),
            grounding_score=round(grounding_score, 3),
            tool_verification_score=round(tool_score, 3),
            hedging_penalty=round(hedging_penalty, 3),
            verifier_agreement=verifier_agreement,
            reasons=reasons,
        )
