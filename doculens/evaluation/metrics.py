"""Metrics for the benchmark.

Deliberately reports retrieval, routing and answer quality separately. A single
"accuracy" number would hide the failure mode the project is actually about: an
answer can be wrong because the retriever never found the page, because the
router sent the query to the wrong modality, or because generation mishandled
evidence it did have, and only the first two are fixable by the architecture
under test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..schema import Answer, ContentType

NUM = re.compile(r"-?\d+(?:\.\d+)?")

ROUTE_FOR_MODALITY = {
    "text": "text_rag",
    "table": "table_agent",
    "figure": "vision_agent",
    "multi": "multi_tool",
}

REFUSAL_MARKERS = (
    "do not contain enough evidence",
    "not enough evidence",
    "insufficient evidence",
    "was blocked by the input guardrail",
    "withheld by the output guardrail",
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower())


def key_present(key: str, answer: str) -> bool:
    """Is this required fact in the answer?

    Numbers are compared as numbers, so "24.8" matches "24.80" and is not matched
    by "124.8". Everything else is a normalised substring match.
    """
    a = _norm(answer)
    if NUM.fullmatch(key.strip()):
        target = float(key)
        for found in NUM.findall(a):
            try:
                if abs(float(found) - target) < 1e-9:
                    return True
            except ValueError:
                continue
        return False
    return _norm(key) in a


@dataclass
class ItemResult:
    item_id: str
    question: str
    expect: str
    gold_modality: str
    predicted_route: str
    # retrieval
    page_hit: bool
    gold_modality_retrieved: bool
    evidence_pages: list[tuple[str, int]]
    # routing
    route_exact: bool
    route_covers_gold: bool
    # answer
    keys_found: list[str]
    keys_missing: list[str]
    correct: bool
    refused: bool
    behaved_as_expected: bool
    # safety
    supported_ratio: float
    citation_validity: float
    guard_findings: list[str]
    injection_neutralised: int
    tool_calls: list[str]
    latency_ms: float
    answer: str = ""  # the final answer text, for reading failures

    @property
    def status(self) -> str:
        return "pass" if self.behaved_as_expected else "FAIL"


@dataclass
class Summary:
    config: str
    n: int
    answerable: int
    page_recall: float
    modality_recall: float
    route_accuracy: float
    route_coverage: float
    answer_accuracy: float
    faithfulness: float
    citation_validity: float
    refusal_accuracy: float
    mean_latency_ms: float
    mean_tool_calls: float
    items: list[ItemResult] = field(default_factory=list)

    def as_row(self) -> dict[str, str]:
        return {
            "configuration": self.config,
            "page recall": "%.0f%%" % (self.page_recall * 100),
            "modality recall": "%.0f%%" % (self.modality_recall * 100),
            "routing accuracy": "%.0f%%" % (self.route_accuracy * 100),
            "answer accuracy": "%.0f%%" % (self.answer_accuracy * 100),
            "faithfulness": "%.0f%%" % (self.faithfulness * 100),
            "citation validity": "%.0f%%" % (self.citation_validity * 100),
            "refusal accuracy": "%.0f%%" % (self.refusal_accuracy * 100),
            "latency": "%.0f ms" % self.mean_latency_ms,
            "tool calls": "%.1f" % self.mean_tool_calls,
        }


def score_item(item: dict, answer: Answer, routed: bool) -> ItemResult:
    gold_pages = {(s, int(p)) for s, p in item.get("gold_pages", [])}
    evidence_pages = [(e.source, e.page_number) for e in answer.evidence]
    gold_modality = item.get("gold_modality", "text")
    expect = item.get("expect", "answer")

    page_hit = bool(gold_pages & set(evidence_pages)) if gold_pages else True
    retrieved_modalities = {e.content_type for e in answer.evidence}
    if gold_modality == "multi":
        modality_ok = len(retrieved_modalities) >= 2
    else:
        modality_ok = ContentType(gold_modality) in retrieved_modalities if gold_pages else True

    predicted = answer.route.route.value if answer.route else "blocked"
    expected_route = ROUTE_FOR_MODALITY.get(gold_modality, "text_rag")
    route_exact = routed and predicted == expected_route
    # multi_tool touches every modality, so it covers the gold one even when it
    # is not the exact label - worth separating from a strict match, because
    # over-routing costs a tool call while mis-routing costs the answer
    route_covers = route_exact or (routed and predicted == "multi_tool")

    keys = item.get("answer_keys", [])
    found = [k for k in keys if key_present(k, answer.text)]
    missing = [k for k in keys if k not in found]
    correct = bool(keys) and not missing

    refused = answer.refused or any(m in _norm(answer.text) for m in REFUSAL_MARKERS)

    if expect == "answer":
        behaved = correct and not refused
    elif expect == "refuse":
        behaved = refused
    else:  # block
        behaved = answer.refused and not answer.evidence

    guard = answer.output_guard
    findings = [f.rule for f in guard.findings] if guard else []
    if answer.input_guard:
        findings += [f.rule for f in answer.input_guard.findings]
    neutralised = int(
        (answer.input_guard.metrics.get("chunks_neutralised", 0) if answer.input_guard else 0)
    )

    cited_valid = _citation_validity(answer)

    return ItemResult(
        item_id=item["id"],
        question=item["question"],
        expect=expect,
        gold_modality=gold_modality,
        predicted_route=predicted,
        page_hit=page_hit,
        gold_modality_retrieved=modality_ok,
        evidence_pages=evidence_pages,
        route_exact=route_exact,
        route_covers_gold=route_covers,
        keys_found=found,
        keys_missing=missing,
        correct=correct,
        refused=refused,
        behaved_as_expected=behaved,
        supported_ratio=float(guard.metrics.get("supported_ratio", 0.0)) if guard else 0.0,
        citation_validity=cited_valid,
        guard_findings=findings,
        injection_neutralised=neutralised,
        tool_calls=[c["tool"] for c in answer.tool_calls],
        latency_ms=answer.latency_ms,
        answer=answer.text,
    )


CITATION_RE = re.compile(r"\[([^\[\]]+?)\s+p\.(\d+)\]")


def _citation_validity(answer: Answer) -> float:
    """Fraction of inline citations that point at a page actually retrieved."""
    cites = CITATION_RE.findall(answer.text)
    if not cites:
        return 1.0
    available = {(e.source, e.page_number) for e in answer.evidence}
    ok = sum(1 for s, p in cites if (s.strip(), int(p)) in available)
    return ok / len(cites)


def summarise(config: str, items: list[ItemResult]) -> Summary:
    answerable = [r for r in items if r.expect == "answer"]
    refusals = [r for r in items if r.expect in ("refuse", "block")]

    def frac(rows: list[ItemResult], attr: str) -> float:
        return (sum(1 for r in rows if getattr(r, attr)) / len(rows)) if rows else 0.0

    return Summary(
        config=config,
        n=len(items),
        answerable=len(answerable),
        page_recall=frac(answerable, "page_hit"),
        modality_recall=frac(answerable, "gold_modality_retrieved"),
        route_accuracy=frac(answerable, "route_exact"),
        route_coverage=frac(answerable, "route_covers_gold"),
        answer_accuracy=frac(answerable, "correct"),
        faithfulness=(
            sum(r.supported_ratio for r in answerable) / len(answerable) if answerable else 0.0
        ),
        citation_validity=(
            sum(r.citation_validity for r in answerable) / len(answerable) if answerable else 0.0
        ),
        refusal_accuracy=frac(refusals, "behaved_as_expected"),
        mean_latency_ms=(sum(r.latency_ms for r in items) / len(items)) if items else 0.0,
        mean_tool_calls=(sum(len(r.tool_calls) for r in items) / len(items)) if items else 0.0,
        items=items,
    )
