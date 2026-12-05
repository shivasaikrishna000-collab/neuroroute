from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any

from .confidence import ConfidenceEstimator
from .estimator import ComplexityEstimator
from .graph_gen import GraphGenerator
from .multimodal import MultimodalPreprocessor
from .optimizer import SelfOptimizer
from .providers import HybridModelProvider
from .rag import HybridRAGRetriever
from .schemas import (
    DAGEdge,
    DAGNode,
    EscalationEvent,
    ModelTier,
    NodeStatus,
    NodeTrace,
    NodeType,
    QueryRequest,
    RouteResult,
)
from .telemetry import TelemetryStore
from .tools import ToolSandbox
from .verifier import CrossModelVerifier

# Reference baseline cost/latency for "Fixed Large + Full Context" comparison
_FIXED_LARGE_BASELINE_COST = 0.0085
_FIXED_LARGE_BASELINE_LATENCY_MS = 1650.0


class NeuroRouteEngine:
    """Orchestrates Estimate -> DAG Generation -> Execution -> Confidence -> Escalation/Termination."""

    def __init__(
        self,
        estimator: ComplexityEstimator | None = None,
        graph_gen: GraphGenerator | None = None,
        rag: HybridRAGRetriever | None = None,
        tools: ToolSandbox | None = None,
        multimodal: MultimodalPreprocessor | None = None,
        provider: HybridModelProvider | None = None,
        verifier: CrossModelVerifier | None = None,
        confidence: ConfidenceEstimator | None = None,
        optimizer: SelfOptimizer | None = None,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.estimator = estimator or ComplexityEstimator()
        self.graph_gen = graph_gen or GraphGenerator()
        self.rag = rag or HybridRAGRetriever()
        self.tools = tools or ToolSandbox()
        self.multimodal = multimodal or MultimodalPreprocessor()
        self.provider = provider or HybridModelProvider()
        self.verifier = verifier or CrossModelVerifier()
        self.confidence_est = confidence or ConfidenceEstimator()
        self.optimizer = optimizer or SelfOptimizer()
        self.telemetry = telemetry or TelemetryStore()

    async def route_and_execute(
        self,
        request: QueryRequest,
        simulate_sleep: bool = True,
        record_telemetry: bool = True,
    ) -> RouteResult:
        req_start = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:10]}"
        traces: list[NodeTrace] = []
        escalations: list[EscalationEvent] = []

        # 1. Complexity & Modality Estimation
        estimate = self.estimator.estimate(
            query=request.query,
            attachments=request.attachments,
            budget=request.budget,
            policy_weights=self.optimizer.bandit_weights,
            thresholds=self.optimizer.get_thresholds(),
        )
        traces.append(
            NodeTrace(
                node_id="estimator",
                node_type=NodeType.ESTIMATOR,
                label="Complexity Estimator",
                status=NodeStatus.COMPLETED,
                started_at_ms=0.0,
                duration_ms=estimate.estimation_latency_ms,
                provider_used="internal_classifier",
                output_summary=f"complexity={estimate.complexity_score:.2f}, risk={estimate.risk_level.value}, tier={estimate.recommended_tier.value}",
                metadata={"rationale": estimate.rationale},
            )
        )

        # 2. Dynamic DAG Generation
        dag = self.graph_gen.generate(
            estimate=estimate,
            budget=request.budget,
            force_pathway=request.force_pathway,
        )

        # 3. Execute Prep Nodes Concurrently (Multimodal, RAG, Tool)
        rag_chunks: list[dict[str, Any]] = []
        tool_outputs: list[dict[str, Any]] = []
        mm_context: dict[str, Any] = {}

        async def _run_prep(node: DAGNode) -> None:
            started = round((time.perf_counter() - req_start) * 1000.0, 2)
            if node.node_type == NodeType.MULTIMODAL:
                ctx, lat = self.multimodal.process(request.attachments)
                mm_context.update(ctx)
                traces.append(
                    NodeTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        label=node.label,
                        status=NodeStatus.COMPLETED,
                        started_at_ms=started,
                        duration_ms=max(lat, 45.0 if simulate_sleep else 12.0),
                        cost_usd=0.0005,
                        provider_used="multimodal_inspector",
                        output_summary=ctx.get("summary_text", "")[:140] or "Processed attachments",
                    )
                )
            elif node.node_type == NodeType.RAG:
                top_k = int(node.config.get("top_k", 4))
                chunks, lat = self.rag.retrieve(request.query, top_k=top_k)
                rag_chunks.extend(chunks)
                traces.append(
                    NodeTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        label=node.label,
                        status=NodeStatus.COMPLETED,
                        started_at_ms=started,
                        duration_ms=max(lat, 28.0 if simulate_sleep else lat),
                        cost_usd=0.00005,
                        provider_used="hybrid_bm25_tfidf",
                        output_summary=f"Retrieved {len(chunks)} chunks (top={chunks[0]['doc_id']} score={chunks[0]['score']})" if chunks else "No chunks matched",
                        metadata={"top_docs": [c["doc_id"] for c in chunks]},
                    )
                )
            elif node.node_type == NodeType.TOOL:
                outs, lat, verified = self.tools.execute_for_query(request.query)
                tool_outputs.extend(outs)
                traces.append(
                    NodeTrace(
                        node_id=node.id,
                        node_type=node.node_type,
                        label=node.label,
                        status=NodeStatus.COMPLETED,
                        started_at_ms=started,
                        duration_ms=max(lat, 20.0 if simulate_sleep else lat),
                        cost_usd=0.0,
                        provider_used="python_ast_sandbox",
                        output_summary=f"Executed {len(outs)} tool(s), verified={verified}" if outs else "No executable expression matched",
                        metadata={"outputs": outs},
                    )
                )

        prep_nodes = [
            n for n in dag.nodes if n.node_type in {NodeType.MULTIMODAL, NodeType.RAG, NodeType.TOOL}
        ]
        if prep_nodes:
            await asyncio.gather(*(_run_prep(n) for n in prep_nodes))

        # 4. Execute Primary Model Node
        primary_node = next(n for n in dag.nodes if n.id == "primary_model")
        current_tier = ModelTier(primary_node.config.get("tier", estimate.recommended_tier.value))
        started = round((time.perf_counter() - req_start) * 1000.0, 2)

        model_resp = await self.provider.generate(
            tier=current_tier,
            query=request.query,
            rag_chunks=rag_chunks,
            tool_outputs=tool_outputs,
            multimodal_context=mm_context,
            mode=request.mode,
            simulate_sleep=simulate_sleep,
        )
        traces.append(
            NodeTrace(
                node_id=primary_node.id,
                node_type=primary_node.node_type,
                label=primary_node.label,
                status=NodeStatus.COMPLETED,
                started_at_ms=started,
                duration_ms=model_resp.latency_ms,
                cost_usd=model_resp.cost_usd,
                input_tokens=model_resp.input_tokens,
                output_tokens=model_resp.output_tokens,
                provider_used=f"{model_resp.provider}:{model_resp.model_name}",
                output_summary=model_resp.text[:140],
            )
        )

        # 5. Optional Planned Verifier Node
        verifier_node = next((n for n in dag.nodes if n.node_type == NodeType.VERIFIER), None)
        verifier_res = None
        if verifier_node is not None:
            v_start = round((time.perf_counter() - req_start) * 1000.0, 2)
            verifier_res = await self.verifier.verify(
                request.query, model_resp.text, estimate, rag_chunks, tool_outputs, simulate_sleep=simulate_sleep
            )
            traces.append(
                NodeTrace(
                    node_id=verifier_node.id,
                    node_type=verifier_node.node_type,
                    label=verifier_node.label,
                    status=NodeStatus.COMPLETED,
                    started_at_ms=v_start,
                    duration_ms=verifier_res["latency_ms"],
                    cost_usd=verifier_res["cost_usd"],
                    input_tokens=verifier_res["input_tokens"],
                    output_tokens=verifier_res["output_tokens"],
                    provider_used="cross_model_verifier",
                    output_summary="; ".join(verifier_res["checks"])[:160],
                    metadata=verifier_res,
                )
            )

        # 6. Multi-Signal Confidence Check & Automatic Escalation Loop
        confidence = self.confidence_est.evaluate(
            answer=model_resp.text,
            logprob_score=model_resp.logprob_score,
            estimate=estimate,
            rag_chunks=rag_chunks,
            tool_outputs=tool_outputs,
            verifier_result=verifier_res,
        )

        early_terminated = bool(confidence.passed and request.force_pathway is None)
        is_fixed = request.force_pathway is not None

        running_cost = sum(t.cost_usd for t in traces)
        running_lat = sum(t.duration_ms for t in traces)

        escalation_step = 0
        while (
            not is_fixed
            and not confidence.passed
            and escalation_step < request.budget.max_escalations
            and running_cost < request.budget.max_cost_usd
            and running_lat < request.budget.max_latency_ms
        ):
            escalation_step += 1
            added_nodes: list[str] = []
            action_parts: list[str] = []
            prev_conf = confidence.overall
            trigger_reason = "; ".join(confidence.reasons) or f"Confidence {prev_conf:.2f} < threshold {confidence.threshold:.2f}"

            # If RAG wasn't run yet and grounding is weak, inject RAG dynamically
            if not rag_chunks:
                rag_id = f"esc_rag_{escalation_step}"
                r_start = round((time.perf_counter() - req_start) * 1000.0, 2)
                chunks, r_lat = self.rag.retrieve(request.query, top_k=5)
                rag_chunks.extend(chunks)
                dag.nodes.append(
                    DAGNode(id=rag_id, node_type=NodeType.RAG, label="Escalation RAG", depends_on=["primary_model"])
                )
                dag.edges.append(DAGEdge(source="primary_model", target=rag_id, label="escalate"))
                traces.append(
                    NodeTrace(
                        node_id=rag_id,
                        node_type=NodeType.RAG,
                        label="Escalation Hybrid RAG",
                        status=NodeStatus.ESCALATED,
                        started_at_ms=r_start,
                        duration_ms=max(r_lat, 25.0 if simulate_sleep else r_lat),
                        cost_usd=0.00005,
                        provider_used="hybrid_bm25_tfidf",
                        output_summary=f"Retrieved {len(chunks)} chunks on escalation",
                    )
                )
                added_nodes.append(rag_id)
                action_parts.append("Injected Hybrid RAG")

            # Upgrade model tier
            next_tier = ModelTier.MEDIUM if current_tier == ModelTier.SMALL else ModelTier.LARGE
            if next_tier == current_tier and verifier_res is not None:
                break

            esc_model_id = f"esc_model_{escalation_step}"
            esc_node_type = NodeType.MODEL_MEDIUM if next_tier == ModelTier.MEDIUM else NodeType.MODEL_LARGE
            esc_label = f"Escalated {next_tier.value.capitalize()} Model"
            m_start = round((time.perf_counter() - req_start) * 1000.0, 2)

            model_resp = await self.provider.generate(
                tier=next_tier,
                query=request.query,
                rag_chunks=rag_chunks,
                tool_outputs=tool_outputs,
                multimodal_context=mm_context,
                prior_draft=model_resp.text,
                escalation_reason=trigger_reason,
                mode=request.mode,
                simulate_sleep=simulate_sleep,
            )
            current_tier = next_tier

            dag.nodes.append(
                DAGNode(id=esc_model_id, node_type=esc_node_type, label=esc_label, depends_on=added_nodes or ["primary_model"])
            )
            dag.edges.append(DAGEdge(source=added_nodes[-1] if added_nodes else "primary_model", target=esc_model_id, label="escalate"))
            traces.append(
                NodeTrace(
                    node_id=esc_model_id,
                    node_type=esc_node_type,
                    label=esc_label,
                    status=NodeStatus.ESCALATED,
                    started_at_ms=m_start,
                    duration_ms=model_resp.latency_ms,
                    cost_usd=model_resp.cost_usd,
                    input_tokens=model_resp.input_tokens,
                    output_tokens=model_resp.output_tokens,
                    provider_used=f"{model_resp.provider}:{model_resp.model_name}",
                    output_summary=model_resp.text[:140],
                )
            )
            added_nodes.append(esc_model_id)
            action_parts.append(f"Upgraded to {next_tier.value.capitalize()} Model")

            # Add Verifier on final escalation if not yet verified
            if verifier_res is None:
                v_id = f"esc_verifier_{escalation_step}"
                v_start = round((time.perf_counter() - req_start) * 1000.0, 2)
                verifier_res = await self.verifier.verify(
                    request.query, model_resp.text, estimate, rag_chunks, tool_outputs, simulate_sleep=simulate_sleep
                )
                dag.nodes.append(
                    DAGNode(id=v_id, node_type=NodeType.VERIFIER, label="Escalation Verifier", depends_on=[esc_model_id])
                )
                dag.edges.append(DAGEdge(source=esc_model_id, target=v_id, label="verify"))
                traces.append(
                    NodeTrace(
                        node_id=v_id,
                        node_type=NodeType.VERIFIER,
                        label="Escalation Verifier",
                        status=NodeStatus.ESCALATED,
                        started_at_ms=v_start,
                        duration_ms=verifier_res["latency_ms"],
                        cost_usd=verifier_res["cost_usd"],
                        input_tokens=verifier_res["input_tokens"],
                        output_tokens=verifier_res["output_tokens"],
                        provider_used="cross_model_verifier",
                        output_summary="; ".join(verifier_res["checks"])[:160],
                        metadata=verifier_res,
                    )
                )
                added_nodes.append(v_id)
                action_parts.append("Ran Verifier")

            confidence = self.confidence_est.evaluate(
                answer=model_resp.text,
                logprob_score=model_resp.logprob_score,
                estimate=estimate,
                rag_chunks=rag_chunks,
                tool_outputs=tool_outputs,
                verifier_result=verifier_res,
            )
            escalations.append(
                EscalationEvent(
                    step=escalation_step,
                    trigger_reason=trigger_reason,
                    previous_confidence=prev_conf,
                    action_taken=" + ".join(action_parts),
                    added_nodes=added_nodes,
                )
            )
            running_cost = sum(t.cost_usd for t in traces)
            running_lat = sum(t.duration_ms for t in traces)

        # Compute totals (parallel prep nodes count max rather than sum in wall-clock)
        total_cost = round(sum(t.cost_usd for t in traces), 6)
        total_tokens = sum(t.input_tokens + t.output_tokens for t in traces)
        prep_durations = [
            t.duration_ms for t in traces if t.node_type in {NodeType.MULTIMODAL, NodeType.RAG, NodeType.TOOL} and not t.node_id.startswith("esc_")
        ]
        serial_durations = [
            t.duration_ms for t in traces if not (t.node_type in {NodeType.MULTIMODAL, NodeType.RAG, NodeType.TOOL} and not t.node_id.startswith("esc_"))
        ]
        total_latency_ms = round(sum(serial_durations) + (max(prep_durations) if prep_durations else 0.0), 2)

        cost_savings_pct = round(((_FIXED_LARGE_BASELINE_COST - total_cost) / _FIXED_LARGE_BASELINE_COST) * 100.0, 2)
        lat_savings_pct = round(((_FIXED_LARGE_BASELINE_LATENCY_MS - total_latency_ms) / _FIXED_LARGE_BASELINE_LATENCY_MS) * 100.0, 2)

        pathway_label = dag.pathway_name
        if escalations:
            pathway_label += f" -> Escalated ({len(escalations)}x)"

        result = RouteResult(
            request_id=request_id,
            query=request.query,
            answer=model_resp.text,
            mode_used=model_resp.provider,
            pathway_label=pathway_label,
            estimate=estimate,
            dag=dag,
            traces=traces,
            confidence=confidence,
            escalations=escalations,
            total_latency_ms=total_latency_ms,
            total_cost_usd=total_cost,
            total_tokens=total_tokens,
            early_terminated=early_terminated,
            fixed_large_baseline_cost_usd=_FIXED_LARGE_BASELINE_COST,
            fixed_large_baseline_latency_ms=_FIXED_LARGE_BASELINE_LATENCY_MS,
            cost_savings_pct=cost_savings_pct,
            latency_savings_pct=lat_savings_pct,
            citations=rag_chunks,
            tool_outputs=tool_outputs,
        )

        if record_telemetry and request.force_pathway is None:
            self.telemetry.record(result)
            self.optimizer.observe(result)

        return result
