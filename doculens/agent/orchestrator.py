"""The agent: the components the question-answering pipeline is made of.

`DocuLensAgent` owns the router, the MCP tool registry, the two guardrails and
the generation backend. The pipeline that strings them together is a LangGraph
state graph built in graph.py:

  1  input guardrail on the query          -> may block outright (conditional edge)
  2  query routing                         -> which tools to call
  3  MCP tool calls per the route           -> evidence
  3b escalation if the evidence is weak     -> conditional edge to all modalities
  4  input guardrail on retrieved content   -> neutralises injected instructions
  5  evidence assembly                      -> dedupe, order, trim
  6  generation (LLM / VLM / extractive)    -> draft answer
  7  output guardrail                       -> grounding, citations, redaction
  8  finalise                               -> answer, or an explicit refusal

The order of 3 and 4 is the part worth noting: retrieved document text is scanned
*after* retrieval and *before* it reaches the prompt. Scanning only the user's
query would leave the actual attack surface of a document QA system - the
documents - unchecked.

`answer_unified` runs the baseline graph: no routing, no specialised tools, one
search against the single multimodal index. Same generation, same guardrails, so
the evaluation isolates the retrieval strategy.
"""

from __future__ import annotations

from ..config import SETTINGS
from ..guardrails.input_guard import InputGuard
from ..guardrails.output_guard import OutputGuard
from ..mcp_layer.registry import ToolRegistry
from ..mcp_layer.tools import DocumentTools
from ..schema import Answer, ContentType, Evidence, Route, RouteDecision
from .graph import build_agentic_graph, build_unified_graph, run_graph
from .router import QueryRouter

MAX_EVIDENCE = 6


class DocuLensAgent:
    def __init__(self, corpus, llm=None, settings=SETTINGS) -> None:
        self.settings = settings
        self.corpus = corpus
        self.llm = llm
        self.tools = DocumentTools(corpus, llm, settings)
        self.registry = ToolRegistry(self.tools)
        self.router = QueryRouter(llm, settings, corpus)
        self.input_guard = InputGuard()
        self.output_guard = OutputGuard(corpus.store.embedder, settings)
        self.graph = build_agentic_graph(self)
        self.unified_graph = build_unified_graph(self)

    # --------------------------------------------------------------- pipeline
    def answer(self, question: str, document_id: str | None = None) -> Answer:
        """Agentic arm: run the LangGraph pipeline (see graph.py)."""
        self.registry.reset_log()
        return run_graph(self.graph, question, document_id)

    def answer_unified(self, question: str, document_id: str | None = None) -> Answer:
        """Baseline arm: one multimodal index, no router, no specialised tools."""
        self.registry.reset_log()
        return run_graph(self.unified_graph, question, document_id)

    # -------------------------------------------------------------- internals
    def _run_tools(
        self,
        query: str,
        decision: RouteDecision,
        document_id: str | None,
        escalation: bool = False,
    ) -> list[Evidence]:
        """Issue the MCP calls the route implies and collect their evidence.

        In additive mode (the default) every route starts from the same search
        the unified baseline runs, and the route only decides which specialist
        readings to add on top. The real-document benchmark showed why: routing
        wins when a fact exists only inside a picture, and loses when committing
        to one modality narrows the search and the right page drops out.
        Specialists run first so that, when a table or figure also comes back
        from the search, deduplication keeps the specialist's reading of it.
        `escalation` marks a second pass, which in additive mode adds only the
        specialists, since the search has already run.
        """
        evidence: list[Evidence] = []
        base: dict = {"query": query}
        if document_id:
            base["document_id"] = document_id

        def search(content_type: str | None, k: int) -> None:
            args = dict(base, k=k)
            if content_type:
                args["content_type"] = content_type
            result = self.registry.call("pdf_search", args)
            for r in result.get("results", []):
                evidence.append(
                    Evidence(
                        content=r["text"],
                        document_id=r["document_id"],
                        source=r["source"],
                        page_number=r["page_number"],
                        content_type=ContentType(r["content_type"]),
                        score=r["score"],
                        origin="pdf_search",
                        chunk_id=r["chunk_id"],
                        detail={"dense": r["dense"], "lexical": r["lexical"]},
                    )
                )

        def tables(k: int) -> None:
            result = self.registry.call("table_extract", dict(base, k=k))
            for t in result.get("tables", []):
                evidence.append(
                    Evidence(
                        content=t.get("rendered", ""),
                        document_id=t["document_id"],
                        source=t["source"],
                        page_number=t["page_number"],
                        content_type=ContentType.TABLE,
                        score=float(t.get("score", 0.0)),
                        origin="table_extract",
                        chunk_id=t.get("table_id"),
                        detail={
                            "derived": t.get("derived", ""),
                            "column": t.get("column"),
                            "aggregation": t.get("aggregation"),
                            "caption": t.get("caption", ""),
                        },
                    )
                )

        def figures(k: int) -> None:
            result = self.registry.call("image_analyze", dict(base, k=k))
            for f in result.get("figures", []):
                evidence.append(
                    Evidence(
                        content=f.get("rendered", ""),
                        document_id=f["document_id"],
                        source=f["source"],
                        page_number=f["page_number"],
                        content_type=ContentType.FIGURE,
                        score=float(f.get("score", 0.0)),
                        origin="image_analyze",
                        chunk_id=f.get("figure_id"),
                        detail={
                            "observations": f.get("observations", []),
                            "series_text": f.get("series_text", ""),
                            "read_by": f.get("read_by", ""),
                            "caption": f.get("caption", ""),
                        },
                    )
                )

        route = decision.route
        if self.settings.specialist_mode == "additive":
            if route in (Route.TABLE_AGENT, Route.MULTI_TOOL):
                tables(2 if route is Route.TABLE_AGENT else 1)
            if route in (Route.VISION_AGENT, Route.MULTI_TOOL):
                figures(1)
            if not escalation:
                search(None, self.settings.top_k)
            return evidence

        if route is Route.TEXT_RAG:
            search("text", self.settings.top_k)
        elif route is Route.TABLE_AGENT:
            tables(2)
            # prose around a table often states what the numbers mean, so a small
            # text search runs alongside the table read
            search("text", 2)
        elif route is Route.VISION_AGENT:
            figures(1)
            search("text", 3)  # the caption and the discussion of the figure
        else:  # MULTI_TOOL
            tables(1)
            figures(1)
            search("text", 3)
        return evidence

    ESCALATION_FLOOR = 0.34

    def _assemble(self, evidence: list[Evidence]) -> list[Evidence]:
        """Deduplicate, then order so the most specific modality leads.

        A table read or a figure reading answers the question more directly than
        the prose that mentions it, so those lead even when a text chunk scores
        slightly higher.
        """
        seen: set[str] = set()
        unique: list[Evidence] = []
        for e in evidence:
            key = e.chunk_id or ("%s:%d:%s" % (e.document_id, e.page_number, e.content[:60]))
            if key in seen:
                continue
            seen.add(key)
            unique.append(e)

        priority = {"table_extract": 0, "image_analyze": 0, "table_agent": 0, "vision_agent": 0}
        unique.sort(key=lambda e: (priority.get(e.origin, 1), -e.score))
        # additive mode keeps the whole unified result alongside up to three
        # specialist readings, so adding a specialist never pushes a page out
        limit = self.settings.top_k + 3 if self.settings.specialist_mode == "additive" else MAX_EVIDENCE
        return unique[:limit]
