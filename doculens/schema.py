"""Core data structures shared by every layer of DocuLens.

Everything that crosses a layer boundary is one of these dataclasses, so the
ingestion output, the MCP tool results, the evidence bundle and the final
answer all speak the same vocabulary.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class ContentType(str, Enum):
    """The three modalities DocuLens indexes separately."""

    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"


class Route(str, Enum):
    """Which retrieval/analysis path the query agent selected."""

    TEXT_RAG = "text_rag"
    TABLE_AGENT = "table_agent"
    VISION_AGENT = "vision_agent"
    MULTI_TOOL = "multi_tool"


class GuardVerdict(str, Enum):
    ALLOW = "allow"
    SANITIZE = "sanitize"
    BLOCK = "block"


@dataclass
class Chunk:
    """One indexed unit of a document, with the metadata needed for citation.

    The metadata fields mirror section 2.1 of the architecture document:
    document_id, page_number, content_type, chunk_id, source, bounding_box.
    """

    chunk_id: str
    document_id: str
    page_number: int
    content_type: ContentType
    text: str
    source: str
    bounding_box: tuple[float, float, float, float] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        return f"{self.source} p.{self.page_number}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["content_type"] = self.content_type.value
        return d


@dataclass
class TableRecord:
    """A table lifted off a page, kept as rows so the table agent can query it."""

    table_id: str
    document_id: str
    page_number: int
    caption: str
    header: list[str]
    rows: list[list[str]]
    bounding_box: tuple[float, float, float, float] | None = None
    source: str = ""

    def as_markdown(self, max_rows: int = 12) -> str:
        head = " | ".join(self.header)
        rule = " | ".join("---" for _ in self.header)
        body = "\n".join(" | ".join(r) for r in self.rows[:max_rows])
        more = "" if len(self.rows) <= max_rows else f"\n… {len(self.rows) - max_rows} more rows"
        return f"{head}\n{rule}\n{body}{more}"

    def flatten(self) -> str:
        """Row-major linearisation used as the table's embedding text."""
        lines = [self.caption] if self.caption else []
        lines.append(" | ".join(self.header))
        for r in self.rows:
            lines.append(" | ".join(f"{h}: {c}" for h, c in zip(self.header, r)))
        return "\n".join(lines)


@dataclass
class FigureRecord:
    """A figure region on a page: its caption, the text drawn inside it, and a
    rendered crop for the vision model."""

    figure_id: str
    document_id: str
    page_number: int
    caption: str
    inner_text: list[str]
    bounding_box: tuple[float, float, float, float]
    image_path: str | None = None
    kind: str = "vector"
    source: str = ""
    # Text inside the figure, bucketed by where it sits relative to the plot
    # area: x_ticks, y_ticks, inside (data labels and legend), above (title).
    elements: dict[str, list[str]] = field(default_factory=dict)

    def flatten(self) -> str:
        lines = [self.caption] if self.caption else []
        if self.inner_text:
            lines.append("Labels in figure: " + ", ".join(self.inner_text))
        return "\n".join(lines) or f"Figure on page {self.page_number}"


@dataclass
class Evidence:
    """A retrieved piece of support for an answer, with its provenance."""

    content: str
    document_id: str
    source: str
    page_number: int
    content_type: ContentType
    score: float
    origin: str  # which tool produced it
    chunk_id: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        return f"[{self.source} p.{self.page_number}]"


@dataclass
class RouteDecision:
    route: Route
    scores: dict[str, float]
    rationale: str
    decided_by: str = "heuristic"
    explicit_refs: dict[str, list[str]] = field(default_factory=dict)

    @property
    def tools(self) -> list[str]:
        return {
            Route.TEXT_RAG: ["pdf_search"],
            Route.TABLE_AGENT: ["pdf_search", "table_extract"],
            Route.VISION_AGENT: ["pdf_search", "image_analyze"],
            Route.MULTI_TOOL: ["pdf_search", "table_extract", "image_analyze"],
        }[self.route]


@dataclass
class GuardFinding:
    rule: str
    severity: str
    detail: str
    span: str = ""


@dataclass
class GuardReport:
    verdict: GuardVerdict
    findings: list[GuardFinding] = field(default_factory=list)
    sanitized: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.verdict is not GuardVerdict.BLOCK


@dataclass
class TraceStep:
    name: str
    layer: str
    detail: str
    duration_ms: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class Answer:
    question: str
    text: str
    evidence: list[Evidence]
    route: RouteDecision | None
    input_guard: GuardReport | None
    output_guard: GuardReport | None
    trace: list[TraceStep] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "unknown"
    refused: bool = False
    latency_ms: float = 0.0

    @property
    def cited_pages(self) -> list[tuple[str, int]]:
        seen: list[tuple[str, int]] = []
        for e in self.evidence:
            key = (e.source, e.page_number)
            if key not in seen:
                seen.append(key)
        return seen


class Timer:
    """Tiny context manager so every trace step carries a real duration."""

    def __init__(self) -> None:
        self.ms = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.ms = (time.perf_counter() - self._t0) * 1000
