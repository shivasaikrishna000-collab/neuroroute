from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class KnowledgeDoc:
    doc_id: str
    title: str
    domain: str
    content: str


_DEFAULT_KNOWLEDGE_BASE: list[KnowledgeDoc] = [
    KnowledgeDoc(
        doc_id="DOC-SEC-01",
        title="Enterprise Data Retention & SOC2 Policy 2026",
        domain="security",
        content=(
            "Under Enterprise Security Policy v4.2, audit logs and telemetry traces must be retained "
            "for 365 days in immutable WORM storage, while raw PII inference payloads are purged after 30 days. "
            "SOC2 Type II requires AES-256 encryption at rest, TLS 1.3 in transit, and quarterly key rotation."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-SLA-02",
        title="NeuroRoute Enterprise SLA & Tier Guarantees",
        domain="sla",
        content=(
            "Tier 2 Enterprise accounts receive a p95 latency SLA of 650 ms for standard RAG queries and "
            "99.95% monthly uptime. Tier 1 Fast Path targets <= 150 ms p95 latency. Automatic escalation "
            "is capped at 2 hops unless strict high-risk verification mode is enabled."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-OPS-03",
        title="Deployment Checklist & Canary Rollback Procedure",
        domain="devops",
        content=(
            "Production deployments follow a 5%-25%-100% canary rollout. Automatic rollback triggers if "
            "error rate exceeds 0.8% over a 3-minute window or p99 latency regresses by more than 40%. "
            "Database schema migrations must remain backward-compatible for at least two releases."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-MED-04",
        title="Clinical Guideline: Stage 2 Hypertension Management",
        domain="medical",
        content=(
            "For Stage 2 hypertension (>=140/90 mmHg), clinical guidelines recommend initiating combination "
            "therapy with two first-line agents from different classes (e.g., ACE inhibitor/ARB plus CCB or thiazide-like diuretic), "
            "reassessing blood pressure within 2 to 4 weeks, and targeting <130/80 mmHg in high-risk cardiovascular patients."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-MED-05",
        title="Anticoagulation Drug Interaction Alert: Warfarin & Amiodarone",
        domain="medical",
        content=(
            "Amiodarone strongly inhibits CYP2C9 and CYP3A4, increasing serum warfarin concentration and INR. "
            "When co-prescribing amiodarone with warfarin, clinicians must empirically reduce the warfarin dose by 30% to 50% "
            "and monitor INR closely every 3-7 days during the first month to prevent major bleeding."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-FIN-06",
        title="Q3 Financial Memo & Operating Margin Summary",
        domain="finance",
        content=(
            "In Q3 FY2026, total revenue reached $142.8M (up 28% YoY), gross margin improved to 74.2%, "
            "and non-GAAP operating margin was 18.6%. Inference compute COGS dropped 34% quarter-over-quarter "
            "following deployment of adaptive model routing and semantic caching."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-COMP-07",
        title="GDPR vs ISO 27001 Compliance Matrix",
        domain="compliance",
        content=(
            "GDPR governs personal data protection, lawful basis, data subject rights (erasure/portability within 30 days), "
            "and 72-hour breach notification to supervisory authorities. ISO 27001 establishes an Information Security "
            "Management System (ISMS) covering Annex A controls across confidentiality, integrity, and availability."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-DB-08",
        title="Distributed Systems: Multi-Region Active-Active Architecture",
        domain="engineering",
        content=(
            "Multi-region active-active databases trade write latency for regional availability. Using Raft/Paxos consensus "
            "across continents adds 80-150 ms per synchronous commit; CRDTs or regional leader partitioning reduce write latency "
            "but require conflict-resolution semantics and careful handling of strict serializability invariants."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-DB-09",
        title="Kafka & PostgreSQL Deadlock Troubleshooting Playbook",
        domain="engineering",
        content=(
            "Cascading deadlocks between Kafka consumers and PostgreSQL commonly occur when batch consumers acquire row locks "
            "in inconsistent primary-key order while consumer poll intervals exceed max.poll.interval.ms (default 300s), "
            "triggering group rebalances. Fix by sorting batch keys deterministically and decoupling heavy DB transactions."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-SEC-10",
        title="OAuth2 / JWT Authentication Hardening Standard",
        domain="security",
        content=(
            "Never accept unsigned JWTs ('alg: none') or allow asymmetric-to-symmetric algorithm confusion (RS256->HS256). "
            "Validate 'iss', 'aud', and 'exp' claims strictly, bind refresh tokens with rotation + reuse detection, "
            "and enforce RBAC/ABAC checks server-side on every resource endpoint to block privilege escalation."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-AI-11",
        title="NeuroRoute Self-Optimizing Policy Specification",
        domain="ai",
        content=(
            "NeuroRoute logs every inference DAG execution—latency, USD cost, multi-signal confidence, and escalation path—and "
            "applies an online contextual bandit / threshold calibration step maximizing R = quality - beta*cost - gamma*latency. "
            "This shifts routing boundaries automatically as workload complexity drifts."
        ),
    ),
    KnowledgeDoc(
        doc_id="DOC-FIN-12",
        title="Liquidity Stress Testing & Basel III LCR Thresholds",
        domain="finance",
        content=(
            "Under Basel III liquidity standards, institutions must maintain a Liquidity Coverage Ratio (LCR) >= 100%, "
            "ensuring High-Quality Liquid Assets (HQLA) cover total net cash outflows over a 30-day acute stress scenario "
            "including deposit run-off and wholesale funding freezes."
        ),
    ),
]


class HybridRAGRetriever:
    """Combines BM25 lexical scoring with TF-IDF cosine similarity for fast hybrid retrieval."""

    def __init__(self, docs: list[KnowledgeDoc] | None = None) -> None:
        self.docs: list[KnowledgeDoc] = list(docs or _DEFAULT_KNOWLEDGE_BASE)
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._doc_tokens: list[list[str]] = []
        self._df: dict[str, int] = {}
        self._avg_len: float = 1.0
        self._tfidf_matrix = None
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        texts = [f"{d.title} {d.domain} {d.content}" for d in self.docs]
        self._tfidf_matrix = self._vectorizer.fit_transform(texts)
        self._doc_tokens = [_TOKEN_RE.findall(t.lower()) for t in texts]
        self._avg_len = sum(len(t) for t in self._doc_tokens) / max(1, len(self._doc_tokens))
        df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for w in set(toks):
                df[w] = df.get(w, 0) + 1
        self._df = df

    def add_document(self, title: str, content: str, domain: str = "custom") -> KnowledgeDoc:
        doc = KnowledgeDoc(
            doc_id=f"DOC-USR-{len(self.docs) + 1:02d}",
            title=title,
            domain=domain,
            content=content,
        )
        self.docs.append(doc)
        self._rebuild_index()
        return doc

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_toks = _TOKEN_RE.findall(query.lower())
        n_docs = len(self.docs)
        scores = np.zeros(n_docs, dtype=float)
        for idx, doc_toks in enumerate(self._doc_tokens):
            doc_len = len(doc_toks)
            tf_map: dict[str, int] = {}
            for w in doc_toks:
                tf_map[w] = tf_map.get(w, 0) + 1
            s = 0.0
            for q in q_toks:
                if q not in tf_map:
                    continue
                df = self._df.get(q, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = tf_map[q]
                denom = tf + k1 * (1.0 - b + b * (doc_len / max(1.0, self._avg_len)))
                s += idf * ((tf * (k1 + 1.0)) / max(1e-9, denom))
            scores[idx] = s
        max_s = float(np.max(scores)) if n_docs else 0.0
        if max_s > 0:
            scores = scores / max_s
        return scores

    def retrieve(self, query: str, top_k: int = 4) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not self.docs:
            return [], 0.0

        q_vec = self._vectorizer.transform([query])
        dense_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]
        bm25_scores = self._bm25_scores(query)
        hybrid = 0.55 * dense_scores + 0.45 * bm25_scores

        top_indices = np.argsort(hybrid)[::-1][:top_k]
        results: list[dict[str, Any]] = []
        for idx in top_indices:
            score = float(hybrid[idx])
            if score < 0.24:
                continue
            d = self.docs[int(idx)]
            results.append(
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "domain": d.domain,
                    "content": d.content,
                    "score": round(score, 4),
                    "bm25": round(float(bm25_scores[idx]), 4),
                    "semantic": round(float(dense_scores[idx]), 4),
                }
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return results, round(elapsed_ms, 2)
