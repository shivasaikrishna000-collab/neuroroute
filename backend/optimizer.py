from __future__ import annotations

from typing import Any

from .schemas import OptimizerState, RouteResult


class SelfOptimizer:
    """Online contextual-bandit / reward-driven policy optimizer for NeuroRoute."""

    def __init__(self) -> None:
        self.easy_threshold = 0.33
        self.moderate_threshold = 0.64
        self.high_risk_threshold = 0.60
        self.confidence_targets = {
            "low": 0.66,
            "medium": 0.76,
            "high": 0.86,
        }
        self.bandit_weights = {
            "length_weight": 0.14,
            "semantic_weight": 0.38,
            "multi_hop_weight": 0.22,
            "risk_weight": 0.18,
            "modality_weight": 0.18,
            "rag_bias": 0.0,
            "tool_bias": 0.0,
        }
        self.observations: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []

    def compute_reward(self, result: RouteResult) -> float:
        # Reward balances confidence/quality against normalized cost & latency + escalation churn
        quality = result.confidence.overall
        norm_cost = min(1.0, result.total_cost_usd / 0.008)
        norm_lat = min(1.0, result.total_latency_ms / 2200.0)
        esc_penalty = 0.12 * len(result.escalations)
        reward = quality - 0.30 * norm_cost - 0.22 * norm_lat - esc_penalty
        return round(reward, 4)

    def observe(self, result: RouteResult) -> float:
        reward = self.compute_reward(result)
        self.observations.append(
            {
                "request_id": result.request_id,
                "complexity": result.estimate.complexity_score,
                "risk": result.estimate.risk_level.value,
                "tier": result.estimate.recommended_tier.value,
                "needs_rag": result.estimate.needs_rag,
                "needs_tool": result.estimate.needs_tool,
                "confidence": result.confidence.overall,
                "escalated": len(result.escalations) > 0,
                "cost_usd": result.total_cost_usd,
                "latency_ms": result.total_latency_ms,
                "reward": reward,
            }
        )
        return reward

    def optimize_step(self) -> OptimizerState:
        """Adjusts routing thresholds & feature biases based on recent reward & escalation telemetry."""
        if not self.observations:
            return self.get_state()

        recent = self.observations[-50:]
        n = len(recent)
        esc_rate = sum(1 for o in recent if o["escalated"]) / n
        avg_conf = sum(o["confidence"] for o in recent) / n
        avg_reward = sum(o["reward"] for o in recent) / n

        # If small-tier queries are escalating often, lower easy_threshold (route earlier to medium)
        small_obs = [o for o in recent if o["tier"] == "small"]
        small_esc_rate = (
            sum(1 for o in small_obs if o["escalated"]) / len(small_obs)
            if small_obs
            else 0.0
        )

        if small_esc_rate > 0.25:
            self.easy_threshold = max(0.22, round(self.easy_threshold - 0.03, 3))
            self.bandit_weights["semantic_weight"] = min(0.46, round(self.bandit_weights["semantic_weight"] + 0.02, 3))
        elif esc_rate < 0.08 and avg_conf > 0.85:
            # Plenty of confidence margin -> relax threshold slightly to save more cost/latency
            self.easy_threshold = min(0.42, round(self.easy_threshold + 0.02, 3))

        # Adjust RAG bias if ungrounded escalations occurred
        rag_needed_esc = sum(1 for o in recent if o["escalated"] and not o["needs_rag"])
        if rag_needed_esc / n > 0.12:
            self.bandit_weights["rag_bias"] = min(0.15, round(self.bandit_weights["rag_bias"] + 0.02, 3))

        # Adjust moderate threshold based on reward vs cost
        high_cost_non_high_risk = sum(
            1 for o in recent if o["risk"] != "high" and o["cost_usd"] > 0.004 and o["confidence"] > 0.88
        )
        if high_cost_non_high_risk / n > 0.2:
            self.moderate_threshold = min(0.74, round(self.moderate_threshold + 0.02, 3))

        self.history.append(
            {
                "step": len(self.history) + 1,
                "observations": n,
                "avg_reward": round(avg_reward, 4),
                "escalation_rate": round(esc_rate, 3),
                "easy_threshold": self.easy_threshold,
                "moderate_threshold": self.moderate_threshold,
                "rag_bias": self.bandit_weights["rag_bias"],
            }
        )
        return self.get_state()

    def get_thresholds(self) -> dict[str, float]:
        return {
            "easy": self.easy_threshold,
            "moderate": self.moderate_threshold,
            "high_risk": self.high_risk_threshold,
        }

    def get_state(self) -> OptimizerState:
        avg_reward = (
            round(sum(o["reward"] for o in self.observations) / len(self.observations), 4)
            if self.observations
            else 0.0
        )
        return OptimizerState(
            total_observations=len(self.observations),
            easy_threshold=self.easy_threshold,
            moderate_threshold=self.moderate_threshold,
            high_risk_threshold=self.high_risk_threshold,
            confidence_targets=dict(self.confidence_targets),
            bandit_weights=dict(self.bandit_weights),
            average_reward=avg_reward,
            optimization_history=list(self.history[-20:]),
        )
