from __future__ import annotations

import uuid
from typing import Optional

from .schemas import (
    BudgetEnvelope,
    ComplexityEstimate,
    DAGEdge,
    DAGNode,
    ExecutionDAG,
    ModelTier,
    NodeType,
)

# Expected cost & latency estimates for graph planning (USD, ms)
_NODE_PROFILE: dict[NodeType, tuple[float, float]] = {
    NodeType.ESTIMATOR: (0.0, 5.0),
    NodeType.MULTIMODAL: (0.0006, 260.0),
    NodeType.RAG: (0.00005, 45.0),
    NodeType.TOOL: (0.0, 35.0),
    NodeType.MODEL_SMALL: (0.00018, 115.0),
    NodeType.MODEL_MEDIUM: (0.0014, 480.0),
    NodeType.MODEL_LARGE: (0.0075, 1650.0),
    NodeType.VERIFIER: (0.0012, 420.0),
}


class GraphGenerator:
    """Dynamically builds an execution DAG and allocates compute budget per input."""

    def generate(
        self,
        estimate: ComplexityEstimate,
        budget: BudgetEnvelope,
        force_pathway: Optional[str] = None,
    ) -> ExecutionDAG:
        dag_id = f"dag_{uuid.uuid4().hex[:8]}"
        nodes: list[DAGNode] = [
            DAGNode(
                id="estimator",
                node_type=NodeType.ESTIMATOR,
                label="Complexity Estimator",
                depends_on=[],
            )
        ]
        edges: list[DAGEdge] = []

        if force_pathway == "fixed_small":
            return self._build_fixed(dag_id, "Fixed Small Baseline", NodeType.MODEL_SMALL, budget, nodes, edges)
        if force_pathway == "fixed_large":
            return self._build_fixed(dag_id, "Fixed Large Baseline", NodeType.MODEL_LARGE, budget, nodes, edges)
        if force_pathway == "fixed_full":
            return self._build_fixed_full(dag_id, budget, nodes, edges)

        # Dynamic adaptive pathway generation
        prep_nodes: list[str] = []

        if estimate.needs_multimodal:
            nodes.append(
                DAGNode(
                    id="multimodal",
                    node_type=NodeType.MULTIMODAL,
                    label="Vision / Audio Processor",
                    depends_on=["estimator"],
                )
            )
            edges.append(DAGEdge(source="estimator", target="multimodal", label="media"))
            prep_nodes.append("multimodal")

        if estimate.needs_rag:
            nodes.append(
                DAGNode(
                    id="rag",
                    node_type=NodeType.RAG,
                    label="Hybrid RAG Retriever",
                    depends_on=["estimator"],
                    config={"top_k": 4 if estimate.risk_level.value != "high" else 6},
                )
            )
            edges.append(DAGEdge(source="estimator", target="rag", label="retrieve"))
            prep_nodes.append("rag")

        if estimate.needs_tool:
            nodes.append(
                DAGNode(
                    id="tool",
                    node_type=NodeType.TOOL,
                    label="Tool Sandbox (Math/Code)",
                    depends_on=["estimator"],
                )
            )
            edges.append(DAGEdge(source="estimator", target="tool", label="compute"))
            prep_nodes.append("tool")

        # Budget-aware tier clamping if user supplied tight SLA
        chosen_tier = estimate.recommended_tier
        if budget.max_latency_ms <= 350 and chosen_tier != ModelTier.SMALL:
            chosen_tier = ModelTier.SMALL
        elif budget.max_cost_usd < 0.002 and chosen_tier == ModelTier.LARGE:
            chosen_tier = ModelTier.MEDIUM

        model_type = {
            ModelTier.SMALL: NodeType.MODEL_SMALL,
            ModelTier.MEDIUM: NodeType.MODEL_MEDIUM,
            ModelTier.LARGE: NodeType.MODEL_LARGE,
        }[chosen_tier]

        model_label = {
            ModelTier.SMALL: "Tier 1: Small Model",
            ModelTier.MEDIUM: "Tier 2: Medium Model",
            ModelTier.LARGE: "Tier 3: Large Reasoning Model",
        }[chosen_tier]

        model_deps = prep_nodes if prep_nodes else ["estimator"]
        nodes.append(
            DAGNode(
                id="primary_model",
                node_type=model_type,
                label=model_label,
                depends_on=model_deps,
                config={"tier": chosen_tier.value},
            )
        )
        for dep in model_deps:
            edges.append(DAGEdge(source=dep, target="primary_model", label="context"))

        # Attach Verifier only for high-risk or complex inputs (if budget allows)
        if estimate.requires_verification and budget.max_cost_usd >= 0.004:
            nodes.append(
                DAGNode(
                    id="verifier",
                    node_type=NodeType.VERIFIER,
                    label="Cross-Model Verifier",
                    depends_on=["primary_model"],
                )
            )
            edges.append(DAGEdge(source="primary_model", target="verifier", label="verify"))

        pathway_parts = []
        if estimate.needs_multimodal:
            pathway_parts.append("Multimodal")
        if estimate.needs_rag:
            pathway_parts.append("RAG")
        if estimate.needs_tool:
            pathway_parts.append("Tool")
        pathway_parts.append(f"{chosen_tier.value.capitalize()} Model")
        if estimate.requires_verification and budget.max_cost_usd >= 0.004:
            pathway_parts.append("Verifier")
        pathway_name = " + ".join(pathway_parts)

        exp_cost, exp_lat = self._estimate_totals(nodes)
        return ExecutionDAG(
            dag_id=dag_id,
            pathway_name=pathway_name,
            nodes=nodes,
            edges=edges,
            allocated_budget=budget,
            expected_latency_ms=round(exp_lat, 1),
            expected_cost_usd=round(exp_cost, 6),
        )

    def _build_fixed(
        self,
        dag_id: str,
        name: str,
        model_type: NodeType,
        budget: BudgetEnvelope,
        nodes: list[DAGNode],
        edges: list[DAGEdge],
    ) -> ExecutionDAG:
        label = "Tier 1: Small Model" if model_type == NodeType.MODEL_SMALL else "Tier 3: Large Reasoning Model"
        nodes.append(
            DAGNode(
                id="primary_model",
                node_type=model_type,
                label=label,
                depends_on=["estimator"],
                config={"tier": "small" if model_type == NodeType.MODEL_SMALL else "large"},
            )
        )
        edges.append(DAGEdge(source="estimator", target="primary_model", label="fixed"))
        exp_cost, exp_lat = self._estimate_totals(nodes)
        return ExecutionDAG(
            dag_id=dag_id,
            pathway_name=name,
            nodes=nodes,
            edges=edges,
            allocated_budget=budget,
            expected_latency_ms=round(exp_lat, 1),
            expected_cost_usd=round(exp_cost, 6),
        )

    def _build_fixed_full(
        self,
        dag_id: str,
        budget: BudgetEnvelope,
        nodes: list[DAGNode],
        edges: list[DAGEdge],
    ) -> ExecutionDAG:
        nodes.extend(
            [
                DAGNode(id="rag", node_type=NodeType.RAG, label="Hybrid RAG Retriever", depends_on=["estimator"]),
                DAGNode(id="tool", node_type=NodeType.TOOL, label="Tool Sandbox (Math/Code)", depends_on=["estimator"]),
                DAGNode(
                    id="primary_model",
                    node_type=NodeType.MODEL_LARGE,
                    label="Tier 3: Large Reasoning Model",
                    depends_on=["rag", "tool"],
                    config={"tier": "large"},
                ),
                DAGNode(id="verifier", node_type=NodeType.VERIFIER, label="Cross-Model Verifier", depends_on=["primary_model"]),
            ]
        )
        edges.extend(
            [
                DAGEdge(source="estimator", target="rag"),
                DAGEdge(source="estimator", target="tool"),
                DAGEdge(source="rag", target="primary_model"),
                DAGEdge(source="tool", target="primary_model"),
                DAGEdge(source="primary_model", target="verifier"),
            ]
        )
        exp_cost, exp_lat = self._estimate_totals(nodes)
        return ExecutionDAG(
            dag_id=dag_id,
            pathway_name="Fixed Full Pipeline (RAG + Tool + Large + Verifier)",
            nodes=nodes,
            edges=edges,
            allocated_budget=budget,
            expected_latency_ms=round(exp_lat, 1),
            expected_cost_usd=round(exp_cost, 6),
        )

    @staticmethod
    def _estimate_totals(nodes: list[DAGNode]) -> tuple[float, float]:
        total_cost = sum(_NODE_PROFILE[n.node_type][0] for n in nodes)
        # Account for parallel prep nodes (RAG + Tool + Multimodal run concurrently)
        prep_latencies = [
            _NODE_PROFILE[n.node_type][1]
            for n in nodes
            if n.node_type in {NodeType.MULTIMODAL, NodeType.RAG, NodeType.TOOL}
        ]
        serial_latencies = [
            _NODE_PROFILE[n.node_type][1]
            for n in nodes
            if n.node_type not in {NodeType.MULTIMODAL, NodeType.RAG, NodeType.TOOL}
        ]
        total_lat = sum(serial_latencies) + (max(prep_latencies) if prep_latencies else 0.0)
        return total_cost, total_lat
