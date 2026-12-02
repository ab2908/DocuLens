"""The question-answering pipelines as LangGraph state graphs.

Each stage of the pipeline is a node that reads the shared state and returns
the fields it changes; the two decisions the pipeline makes at run time are
conditional edges rather than if-statements buried in one long function.

Agentic arm (`build_agentic_graph`):

    guard_query --blocked--> refuse ---------------------------------> END
        |
        +--> route_query --> call_tools --weak evidence--> escalate --+
                                  |                                   |
                                  +-----------------------------------+--> guard_content
        --> assemble_evidence --> generate --> guard_answer --> finalise --> END

Unified baseline (`build_unified_graph`): the same guardrails, assembly and
generation nodes, but a single `unified_search` over the multimodal index in
place of routing and the specialised tools. Sharing nodes is what keeps the
comparison fair: the two graphs differ only in how evidence is found.

The nodes call the MCP tool registry, the router, the guardrails and the
generation backend owned by `DocuLensAgent`; this module only wires them.
"""

from __future__ import annotations

import operator
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..schema import (
    Answer,
    ContentType,
    Evidence,
    GuardReport,
    GuardVerdict,
    Route,
    RouteDecision,
    Timer,
    TraceStep,
)

if TYPE_CHECKING:  # pragma: no cover
    from .orchestrator import DocuLensAgent


class PipelineState(TypedDict, total=False):
    question: str
    document_id: str | None
    started: float  # perf_counter at entry, for the end-to-end latency
    query: str  # the question after input sanitisation
    in_report: GuardReport
    decision: RouteDecision
    evidence: list[Evidence]
    draft: str
    out_report: GuardReport
    # every node appends its own steps; the reducer concatenates them
    trace: Annotated[list[TraceStep], operator.add]
    answer: Answer


BLOCKED_TEXT = (
    "This request was blocked by the input guardrail: it contains "
    "instructions aimed at the system rather than a question about "
    "the documents. Rules triggered: %s."
)


def _elapsed_ms(state: PipelineState) -> float:
    return (time.perf_counter() - state["started"]) * 1000


# --------------------------------------------------------------------------- #
# nodes shared by both graphs
# --------------------------------------------------------------------------- #
def _guard_query(agent: "DocuLensAgent", record: bool):
    def guard_query(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            report = agent.input_guard.check_query(state["question"])
        out: dict[str, Any] = {"in_report": report, "query": report.sanitized or state["question"]}
        if record:
            out["trace"] = [
                TraceStep(
                    name="guardrail_1_query",
                    layer="safety",
                    detail="%s (injection score %.2f, %d finding(s))"
                    % (
                        report.verdict.value,
                        report.metrics.get("injection_score", 0.0),
                        len(report.findings),
                    ),
                    duration_ms=t.ms,
                    payload={"verdict": report.verdict.value},
                )
            ]
        return out

    return guard_query


def _after_guard_query(next_node: str):
    def decide(state: PipelineState) -> str:
        return "refuse" if state["in_report"].verdict is GuardVerdict.BLOCK else next_node

    return decide


def _refuse(agent: "DocuLensAgent"):
    def refuse(state: PipelineState) -> dict[str, Any]:
        report = state["in_report"]
        return {
            "answer": Answer(
                question=state["question"],
                text=BLOCKED_TEXT % ", ".join(sorted({f.rule for f in report.findings})),
                evidence=[],
                route=None,
                input_guard=report,
                output_guard=None,
                trace=state.get("trace", []),
                tool_calls=[],
                backend=getattr(agent.llm, "name", "none"),
                refused=True,
                latency_ms=_elapsed_ms(state),
            )
        }

    return refuse


def _guard_content(agent: "DocuLensAgent", merge: bool):
    def guard_content(state: PipelineState) -> dict[str, Any]:
        evidence = state.get("evidence", [])
        with Timer() as t:
            content = agent.input_guard.check_evidence(evidence)  # neutralises in place
        if not merge:
            return {}
        report = state["in_report"]
        report.findings.extend(content.findings)
        if content.findings and report.verdict is GuardVerdict.ALLOW:
            report.verdict = GuardVerdict.SANITIZE
        report.metrics.update(
            {
                "content_injection_score": content.metrics.get("injection_score", 0.0),
                "chunks_neutralised": content.metrics.get("chunks_neutralised", 0.0),
            }
        )
        return {
            "in_report": report,
            "trace": [
                TraceStep(
                    name="guardrail_1_content",
                    layer="safety",
                    detail="scanned %d chunk(s), neutralised %d"
                    % (
                        content.metrics.get("chunks_scanned", 0),
                        content.metrics.get("chunks_neutralised", 0),
                    ),
                    duration_ms=t.ms,
                    payload={"findings": len(content.findings)},
                )
            ],
        }

    return guard_content


def _assemble_evidence(agent: "DocuLensAgent", record: bool):
    def assemble_evidence(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            evidence = agent._assemble(state.get("evidence", []))
        out: dict[str, Any] = {"evidence": evidence}
        if record:
            out["trace"] = [
                TraceStep(
                    name="evidence_builder",
                    layer="context",
                    detail="%d item(s) kept: %s"
                    % (
                        len(evidence),
                        ", ".join("%s p.%d" % (e.source, e.page_number) for e in evidence) or "none",
                    ),
                    duration_ms=t.ms,
                    payload={"pages": [[e.source, e.page_number] for e in evidence]},
                )
            ]
        return out

    return assemble_evidence


def _generate(agent: "DocuLensAgent", record: bool):
    def generate(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            draft = agent.llm.generate(state["query"], state["evidence"])
        out: dict[str, Any] = {"draft": draft}
        if record:
            out["trace"] = [
                TraceStep(
                    name="generation",
                    layer="generation",
                    detail="%s produced %d characters" % (agent.llm.name, len(draft)),
                    duration_ms=t.ms,
                    payload={"backend": agent.llm.name},
                )
            ]
        return out

    return generate


def _guard_answer(agent: "DocuLensAgent", record: bool):
    def guard_answer(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            report = agent.output_guard.check(state["draft"], state["evidence"], question=state["query"])
        out: dict[str, Any] = {"out_report": report}
        if record:
            out["trace"] = [
                TraceStep(
                    name="guardrail_2_answer",
                    layer="safety",
                    detail="%s | %.0f%% of sentences supported | %d finding(s)"
                    % (
                        report.verdict.value,
                        report.metrics.get("supported_ratio", 0) * 100,
                        len(report.findings),
                    ),
                    duration_ms=t.ms,
                    payload={"verdict": report.verdict.value, "metrics": report.metrics},
                )
            ]
        return out

    return guard_answer


# --------------------------------------------------------------------------- #
# agentic-only nodes
# --------------------------------------------------------------------------- #
def _route_query(agent: "DocuLensAgent"):
    def route_query(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            decision = agent.router.route(state["query"])
        return {
            "decision": decision,
            "trace": [
                TraceStep(
                    name="query_router",
                    layer="agent",
                    detail="%s via %s | %s" % (decision.route.value, decision.decided_by, decision.rationale),
                    duration_ms=t.ms,
                    payload={"route": decision.route.value, "scores": decision.scores},
                )
            ],
        }

    return route_query


def _call_tools(agent: "DocuLensAgent"):
    def call_tools(state: PipelineState) -> dict[str, Any]:
        with Timer() as t:
            evidence = agent._run_tools(state["query"], state["decision"], state.get("document_id"))
        log = agent.registry.log
        return {
            "evidence": evidence,
            "trace": [
                TraceStep(
                    name="mcp_tool_calls",
                    layer="tools",
                    detail="%d call(s): %s -> %d evidence item(s)"
                    % (len(log), ", ".join(c.name for c in log), len(evidence)),
                    duration_ms=t.ms,
                    payload={"calls": agent.registry.as_dicts()},
                )
            ],
        }

    return call_tools


def _after_tools(agent: "DocuLensAgent"):
    """The router commits to one modality before seeing any evidence, so a
    wrong commitment is invisible at routing time. If the specialist it chose
    came back with nothing convincing, widen to the other modalities rather
    than generating from weak evidence."""

    def decide(state: PipelineState) -> str:
        if state["decision"].route is Route.MULTI_TOOL:
            return "guard_content"
        evidence = state.get("evidence", [])
        best = max((e.score for e in evidence), default=0.0)
        if evidence and best >= agent.ESCALATION_FLOOR:
            return "guard_content"
        return "escalate"

    return decide


def _escalate(agent: "DocuLensAgent"):
    def escalate(state: PipelineState) -> dict[str, Any]:
        decision = state["decision"]
        with Timer() as t:
            widened = RouteDecision(
                route=Route.MULTI_TOOL,
                scores=decision.scores,
                rationale="escalated",
                decided_by=decision.decided_by,
            )
            evidence = state.get("evidence", []) + agent._run_tools(
                state["query"], widened, state.get("document_id"), escalation=True
            )
        return {
            "evidence": evidence,
            "decision": replace(
                decision,
                route=Route.MULTI_TOOL,
                rationale=decision.rationale + " | escalated: primary retriever returned weak evidence",
            ),
            "trace": [
                TraceStep(
                    name="route_escalation",
                    layer="agent",
                    detail="%s returned weak evidence; widened to all modalities -> %d item(s)"
                    % (decision.route.value, len(evidence)),
                    duration_ms=t.ms,
                    payload={"escalated_from": decision.route.value},
                )
            ],
        }

    return escalate


REFUSAL_MARKERS = ("do not contain enough evidence", "not enough evidence")


def _finalise(agent: "DocuLensAgent"):
    def finalise(state: PipelineState) -> dict[str, Any]:
        report, draft = state["out_report"], state["draft"]
        blocked = report.verdict is GuardVerdict.BLOCK
        if blocked:
            if "off_topic_answer" in {f.rule for f in report.findings}:
                text = (
                    "The documents do not contain enough evidence to answer this. The "
                    "retrieved passages are about a different subject, so the drafted "
                    "answer was withheld by the output guardrail."
                )
            else:
                text = (
                    "The documents do not contain enough evidence to answer this reliably. "
                    "The drafted answer was withheld by the output guardrail because only "
                    "%.0f%% of it was supported by the retrieved evidence."
                    % (report.metrics.get("supported_ratio", 0) * 100)
                )
        else:
            text = report.sanitized or draft
        # The generator can also decline on its own, when nothing retrieved
        # addresses the question; that is a refusal too.
        refused = blocked or any(m in text.lower() for m in REFUSAL_MARKERS)
        return {
            "answer": Answer(
                question=state["question"],
                text=text,
                evidence=state["evidence"],
                route=state["decision"],
                input_guard=state["in_report"],
                output_guard=report,
                trace=state.get("trace", []),
                tool_calls=agent.registry.as_dicts(),
                backend=agent.llm.name,
                refused=refused,
                latency_ms=_elapsed_ms(state),
            )
        }

    return finalise


# --------------------------------------------------------------------------- #
# unified-baseline-only nodes
# --------------------------------------------------------------------------- #
def _unified_search(agent: "DocuLensAgent"):
    def unified_search(state: PipelineState) -> dict[str, Any]:
        args: dict[str, Any] = {"query": state["query"], "k": agent.settings.top_k}
        if state.get("document_id"):
            args["document_id"] = state["document_id"]
        with Timer() as t:
            result = agent.registry.call("pdf_search", args)
        evidence = [
            Evidence(
                content=r["text"],
                document_id=r["document_id"],
                source=r["source"],
                page_number=r["page_number"],
                content_type=ContentType(r["content_type"]),
                score=r["score"],
                origin="unified_rag",
                chunk_id=r["chunk_id"],
                detail={"dense": r["dense"], "lexical": r["lexical"]},
            )
            for r in result.get("results", [])
        ]
        return {
            "evidence": evidence,
            "trace": [
                TraceStep(
                    name="unified_retrieval",
                    layer="tools",
                    detail="single multimodal index -> %d item(s)" % len(evidence),
                    duration_ms=t.ms,
                )
            ],
        }

    return unified_search


def _finalise_unified(agent: "DocuLensAgent"):
    def finalise_unified(state: PipelineState) -> dict[str, Any]:
        report, draft = state["out_report"], state["draft"]
        refused = report.verdict is GuardVerdict.BLOCK
        return {
            "answer": Answer(
                question=state["question"],
                text=(
                    "The documents do not contain enough evidence to answer this reliably."
                    if refused
                    else (report.sanitized or draft)
                ),
                evidence=state["evidence"],
                route=RouteDecision(
                    route=Route.TEXT_RAG,
                    scores={},
                    rationale="baseline: no routing, unified multimodal index",
                    decided_by="baseline",
                ),
                input_guard=state["in_report"],
                output_guard=report,
                trace=state.get("trace", []),
                tool_calls=agent.registry.as_dicts(),
                backend=agent.llm.name,
                refused=refused,
                latency_ms=_elapsed_ms(state),
            )
        }

    return finalise_unified


# --------------------------------------------------------------------------- #
# graph builders
# --------------------------------------------------------------------------- #
def build_agentic_graph(agent: "DocuLensAgent"):
    g = StateGraph(PipelineState)
    g.add_node("guard_query", _guard_query(agent, record=True))
    g.add_node("refuse", _refuse(agent))
    g.add_node("route_query", _route_query(agent))
    g.add_node("call_tools", _call_tools(agent))
    g.add_node("escalate", _escalate(agent))
    g.add_node("guard_content", _guard_content(agent, merge=True))
    g.add_node("assemble_evidence", _assemble_evidence(agent, record=True))
    g.add_node("generate", _generate(agent, record=True))
    g.add_node("guard_answer", _guard_answer(agent, record=True))
    g.add_node("finalise", _finalise(agent))

    g.add_edge(START, "guard_query")
    g.add_conditional_edges("guard_query", _after_guard_query("route_query"), ["refuse", "route_query"])
    g.add_edge("refuse", END)
    g.add_edge("route_query", "call_tools")
    g.add_conditional_edges("call_tools", _after_tools(agent), ["escalate", "guard_content"])
    g.add_edge("escalate", "guard_content")
    g.add_edge("guard_content", "assemble_evidence")
    g.add_edge("assemble_evidence", "generate")
    g.add_edge("generate", "guard_answer")
    g.add_edge("guard_answer", "finalise")
    g.add_edge("finalise", END)
    return g.compile()


def build_unified_graph(agent: "DocuLensAgent"):
    """The baseline: same guardrails and generator, one search, no routing.
    It keeps the Phase 1 baseline's behaviour exactly, including a trace that
    records only the retrieval step."""
    g = StateGraph(PipelineState)
    g.add_node("guard_query", _guard_query(agent, record=False))
    g.add_node("refuse", _refuse(agent))
    g.add_node("unified_search", _unified_search(agent))
    g.add_node("guard_content", _guard_content(agent, merge=False))
    g.add_node("assemble_evidence", _assemble_evidence(agent, record=False))
    g.add_node("generate", _generate(agent, record=False))
    g.add_node("guard_answer", _guard_answer(agent, record=False))
    g.add_node("finalise", _finalise_unified(agent))

    g.add_edge(START, "guard_query")
    g.add_conditional_edges("guard_query", _after_guard_query("unified_search"), ["refuse", "unified_search"])
    g.add_edge("refuse", END)
    g.add_edge("unified_search", "guard_content")
    g.add_edge("guard_content", "assemble_evidence")
    g.add_edge("assemble_evidence", "generate")
    g.add_edge("generate", "guard_answer")
    g.add_edge("guard_answer", "finalise")
    g.add_edge("finalise", END)
    return g.compile()


def run_graph(graph, question: str, document_id: str | None = None) -> Answer:
    state = graph.invoke(
        {"question": question, "document_id": document_id, "started": time.perf_counter(), "trace": []}
    )
    return state["answer"]
