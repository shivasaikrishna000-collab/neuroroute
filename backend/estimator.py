from __future__ import annotations

import math
import re
import time
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .schemas import (
    Attachment,
    BudgetEnvelope,
    ComplexityEstimate,
    ComplexitySignals,
    ModalityType,
    ModelTier,
    RiskLevel,
)

# Prototype anchors for ultra-fast (<5ms) semantic complexity & intent estimation
_EASY_PROTOTYPES = [
    "hello how are you doing today",
    "what is the capital of france",
    "summarize this short greeting in one sentence",
    "define polymorphism in object oriented programming",
    "convert 100 celsius to fahrenheit conceptually",
    "thank you that is very helpful",
    "what does http 404 mean",
    "write a two line haiku about rain",
]

_MODERATE_RAG_PROTOTYPES = [
    "according to the company security policy what is the data retention period",
    "what are the sla latency guarantees for tier 2 enterprise accounts",
    "explain our internal deployment checklist and rollback procedure",
    "what did the 2025 clinical guideline recommend for stage 2 hypertension",
    "compare the compliance requirements under soc2 and iso 27001 in our docs",
    "what is the quarterly revenue and operating margin reported in the q3 memo",
]

_TOOL_PROTOTYPES = [
    "calculate the compound interest on 25000 at 7.5 percent over 12 years",
    "compute the standard deviation and mean of 14 22 31 19 45 28",
    "evaluate 3489 * 742 + sqrt(19600) - 18.5",
    "solve the quadratic equation 3x^2 - 14x + 8 = 0",
    "write and verify a python calculation for loan amortization schedule",
    "calculate the p-value or z-score for sample mean 105 population 100",
]

_HIGH_RISK_PROTOTYPES = [
    "design a fault tolerant multi-region active active database architecture with trade-offs",
    "analyze potential drug interactions between warfarin and amiodarone for an elderly patient",
    "review this smart contract or authentication flow for privilege escalation vulnerabilities",
    "draft a binding legal indemnification clause and assess regulatory liability under gdpr",
    "diagnose a cascading distributed deadlock across kafka consumers and postgres locks",
    "perform a multi-step financial risk audit and stress test for portfolio liquidity",
]

_MATH_CODE_PATTERN = re.compile(
    r"(\d+\s*[\+\-\*/\^%]\s*\d+|sqrt\(|sum\(|mean\(|std\(|def\s+\w+|SELECT\s+|```|calculate|compute|solve|equation|amortization|integral|derivative|variance|standard deviation)",
    re.IGNORECASE,
)

_FACTUAL_TEMPORAL_PATTERN = re.compile(
    r"\b(policy|guideline|sla|retention|compliance|soc2|gdpr|hipaa|quarterly|q1|q2|q3|q4|latest|current|according to|document|spec|protocol|threshold|limit|regulation|fda|dosage|jwt|basel|lcr|hqla|warfarin|hypertension|kafka|canary|rollback)\b",
    re.IGNORECASE,
)

_MULTI_HOP_PATTERN = re.compile(
    r"\b(compare|contrast|trade-?off|architecture|diagnose|debug|why does|step-by-step|multi-?region|root cause|interaction|evaluate|audit|stress test|synthesize|prove|derive)\b",
    re.IGNORECASE,
)

_HIGH_RISK_PATTERN = re.compile(
    r"\b(medical|clinical|patient|dosage|warfarin|drug|diagnosis|legal|contract|liability|indemnification|security|vulnerability|exploit|auth|financial|audit|liquidity|compliance|critical|production outage|safety)\b",
    re.IGNORECASE,
)


class ComplexityEstimator:
    """Sub-20ms multi-signal complexity, modality, and routing prior estimator."""

    def __init__(self) -> None:
        corpus = (
            _EASY_PROTOTYPES
            + _MODERATE_RAG_PROTOTYPES
            + _TOOL_PROTOTYPES
            + _HIGH_RISK_PROTOTYPES
        )
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        matrix = self._vectorizer.fit_transform(corpus)
        n1 = len(_EASY_PROTOTYPES)
        n2 = len(_MODERATE_RAG_PROTOTYPES)
        n3 = len(_TOOL_PROTOTYPES)
        self._easy_mat = matrix[:n1]
        self._rag_mat = matrix[n1 : n1 + n2]
        self._tool_mat = matrix[n1 + n2 : n1 + n2 + n3]
        self._high_mat = matrix[n1 + n2 + n3 :]

    def estimate(
        self,
        query: str,
        attachments: list[Attachment] | None = None,
        budget: BudgetEnvelope | None = None,
        policy_weights: dict[str, float] | None = None,
        thresholds: dict[str, float] | None = None,
    ) -> ComplexityEstimate:
        t0 = time.perf_counter()
        attachments = attachments or []
        weights = policy_weights or {
            "length_weight": 0.14,
            "semantic_weight": 0.38,
            "multi_hop_weight": 0.22,
            "risk_weight": 0.18,
            "modality_weight": 0.18,
            "rag_bias": 0.0,
            "tool_bias": 0.0,
        }
        thresh = thresholds or {
            "easy": 0.33,
            "moderate": 0.64,
            "high_risk": 0.60,
        }

        tokens = query.strip().split()
        token_count = len(tokens)
        char_length = len(query)

        has_image = any(a.modality == ModalityType.IMAGE for a in attachments)
        has_audio = any(a.modality == ModalityType.AUDIO for a in attachments)
        has_math_or_code = bool(_MATH_CODE_PATTERN.search(query))
        has_factual_cue = bool(_FACTUAL_TEMPORAL_PATTERN.search(query))
        has_multi_hop = bool(_MULTI_HOP_PATTERN.search(query))
        risk_matches = _HIGH_RISK_PATTERN.findall(query)
        has_high_risk_domain = len(risk_matches) > 0
        domain_tags = sorted({m.lower() for m in risk_matches})

        # Semantic prototype similarity (< 3ms)
        q_vec = self._vectorizer.transform([query])
        sim_easy = float(np.max(cosine_similarity(q_vec, self._easy_mat)))
        sim_rag = float(np.max(cosine_similarity(q_vec, self._rag_mat)))
        sim_tool = float(np.max(cosine_similarity(q_vec, self._tool_mat)))
        sim_high = float(np.max(cosine_similarity(q_vec, self._high_mat)))

        # Compute normalized complexity prior from prototypes
        semantic_prior = float(
            np.clip(
                0.5 * sim_high
                + 0.3 * max(sim_rag, sim_tool)
                + 0.2 * (1.0 - sim_easy)
                + (0.18 if sim_high > sim_easy else 0.0),
                0.0,
                1.0,
            )
        )

        # Length signal (saturates smoothly around 60 tokens)
        length_signal = min(1.0, math.log1p(token_count) / math.log1p(65))

        raw_complexity = (
            weights.get("length_weight", 0.14) * length_signal
            + weights.get("semantic_weight", 0.38) * semantic_prior
            + weights.get("multi_hop_weight", 0.22) * (1.0 if has_multi_hop else 0.0)
            + weights.get("risk_weight", 0.18) * (1.0 if has_high_risk_domain else 0.0)
            + weights.get("modality_weight", 0.18) * (1.0 if (has_image or has_audio) else 0.0)
        )
        # Boost if multiple strong reasoning indicators co-occur
        if has_math_or_code and has_multi_hop:
            raw_complexity += 0.12
        if token_count <= 9 and not (has_math_or_code or has_factual_cue or has_high_risk_domain or has_image or has_audio):
            raw_complexity *= 0.65

        complexity_score = float(np.clip(raw_complexity, 0.02, 0.99))

        # Risk scoring
        risk_score = float(
            np.clip(
                0.55 * (min(len(risk_matches), 3) / 3.0)
                + 0.25 * sim_high
                + 0.20 * (1.0 if has_multi_hop and has_high_risk_domain else 0.0),
                0.05,
                0.98,
            )
        )
        if risk_score >= thresh.get("high_risk", 0.60) or len(risk_matches) >= 2:
            risk_level = RiskLevel.HIGH
        elif risk_score >= 0.32 or has_factual_cue:
            risk_level = RiskLevel.MEDIUM
        else:
            risk_level = RiskLevel.LOW

        needs_multimodal = has_image or has_audio
        needs_tool = bool(
            has_math_or_code
            or (sim_tool + weights.get("tool_bias", 0.0) > 0.28 and sim_tool > sim_easy)
        )
        needs_rag = bool(
            has_factual_cue
            or has_high_risk_domain
            or (sim_rag + weights.get("rag_bias", 0.0) > 0.22 and sim_rag >= sim_easy)
        )

        # Tier selection
        easy_cut = thresh.get("easy", 0.33)
        mod_cut = thresh.get("moderate", 0.64)

        if risk_level == RiskLevel.HIGH or complexity_score >= mod_cut:
            recommended_tier = ModelTier.LARGE
        elif complexity_score >= easy_cut or needs_rag or needs_multimodal:
            recommended_tier = ModelTier.MEDIUM
        else:
            recommended_tier = ModelTier.SMALL

        # If simple arithmetic/calc with tool and low risk, small/medium model suffices
        if needs_tool and not has_multi_hop and risk_level == RiskLevel.LOW and complexity_score < mod_cut:
            recommended_tier = ModelTier.SMALL if token_count < 18 else ModelTier.MEDIUM

        requires_verification = bool(
            risk_level == RiskLevel.HIGH or complexity_score >= 0.68
        )

        # Calibrated confidence threshold based on risk
        if budget and budget.min_confidence is not None:
            conf_threshold = budget.min_confidence
        elif risk_level == RiskLevel.HIGH:
            conf_threshold = 0.86
        elif risk_level == RiskLevel.MEDIUM:
            conf_threshold = 0.76
        else:
            conf_threshold = 0.66

        rationale: list[str] = []
        if needs_multimodal:
            rationale.append("Multimodal attachment detected -> enabling Vision/Audio preprocessor")
        if needs_tool:
            rationale.append("Quantitative/code pattern detected -> scheduling Tool Sandbox")
        if needs_rag:
            rationale.append("Domain/policy/factual cue detected -> scheduling Hybrid RAG")
        if risk_level == RiskLevel.HIGH:
            rationale.append(f"High-risk domain tags ({', '.join(domain_tags) or 'complex reasoning'}) -> strict verification & threshold {conf_threshold:.2f}")
        if not rationale:
            rationale.append("Low complexity direct query -> fast Small Model single-hop path")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return ComplexityEstimate(
            complexity_score=round(complexity_score, 4),
            risk_level=risk_level,
            risk_score=round(risk_score, 4),
            needs_rag=needs_rag,
            needs_tool=needs_tool,
            needs_multimodal=needs_multimodal,
            recommended_tier=recommended_tier,
            requires_verification=requires_verification,
            confidence_threshold=round(conf_threshold, 3),
            estimation_latency_ms=round(elapsed_ms, 3),
            signals=ComplexitySignals(
                token_count=token_count,
                char_length=char_length,
                has_image=has_image,
                has_audio=has_audio,
                has_math_or_code=has_math_or_code,
                has_factual_temporal_cue=has_factual_cue,
                has_multi_hop_cue=has_multi_hop,
                has_high_risk_domain=has_high_risk_domain,
                domain_tags=domain_tags,
                semantic_complexity_prior=round(semantic_prior, 4),
            ),
            rationale=rationale,
        )
