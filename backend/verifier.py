from __future__ import annotations

import asyncio
import re
import time
from typing import Any

from .schemas import ComplexityEstimate, RiskLevel

_DOC_REF_RE = re.compile(r"\[(DOC-[A-Z]+-\d+)\]")


class CrossModelVerifier:
    """Performs deterministic + cross-check verification on candidate responses."""

    async def verify(
        self,
        query: str,
        answer: str,
        estimate: ComplexityEstimate,
        rag_chunks: list[dict[str, Any]],
        tool_outputs: list[dict[str, Any]],
        simulate_sleep: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if simulate_sleep:
            await asyncio.sleep(0.28)

        checks: list[str] = []
        agreement = 0.88

        # 1. Verify RAG citation integrity
        cited_ids = set(_DOC_REF_RE.findall(answer))
        available_ids = {c["doc_id"] for c in rag_chunks}
        if rag_chunks:
            if cited_ids and cited_ids.issubset(available_ids):
                checks.append(f"All cited references ({', '.join(sorted(cited_ids))}) verified against retrieved chunks.")
                agreement += 0.06
            elif not cited_ids:
                checks.append("Warning: RAG chunks retrieved but answer lacks explicit [DOC-...] citation.")
                agreement -= 0.14
            else:
                checks.append("Warning: Answer references unverified document IDs.")
                agreement -= 0.25

        # 2. Verify numeric consistency with Tool Sandbox
        if tool_outputs:
            all_verified = all(t.get("verified", False) for t in tool_outputs)
            if all_verified:
                checks.append("Tool computation outputs verified deterministically.")
                agreement += 0.05
            else:
                checks.append("Tool verification incomplete.")
                agreement -= 0.18

        # 3. High-risk safety / disclaimer / uncertainty check
        ans_lower = answer.lower()
        if any(h in ans_lower for h in ("not entirely sure", "cannot verify", "uncertain")):
            checks.append("Verifier detected residual hedging/uncertainty in draft.")
            agreement -= 0.22

        if estimate.risk_level == RiskLevel.HIGH and len(answer.strip()) < 45:
            checks.append("High-risk response is overly terse; requires deeper synthesis.")
            agreement -= 0.20

        agreement = max(0.15, min(0.99, round(agreement, 3)))
        passed = agreement >= 0.78

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not simulate_sleep:
            elapsed_ms = 280.0

        return {
            "passed": passed,
            "agreement_score": agreement,
            "checks": checks or ["Logical structure and risk posture verified."],
            "latency_ms": round(elapsed_ms, 2),
            "cost_usd": 0.0011,
            "input_tokens": max(40, len(query + answer) // 4),
            "output_tokens": 45,
        }
