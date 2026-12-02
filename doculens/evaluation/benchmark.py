"""The experiment the proposal sets out to run.

Two configurations over the same corpus, the same embeddings, the same generator
and the same guardrails. The only difference is how evidence is found:

  unified  one multimodal index. Text, table and figure chunks are embedded into
           the same vector space and ranked together by a single search. No
           router, no specialised analysis.
  agentic  a router picks the modality, then a specialised tool reads it - the
           table agent resolves columns and computes comparisons, the vision
           agent recovers the plotted series - and the router escalates to all
           modalities when its first choice returns weak evidence.

Holding everything else constant is the point. Any difference in the numbers is
attributable to the retrieval strategy rather than to a better model or a
different prompt.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from ..config import SETTINGS
from ..schema import Answer
from .metrics import ItemResult, Summary, score_item, summarise

DEFAULT_BENCHMARK = SETTINGS.root / "benchmark" / "questions.json"


def load_benchmark(path: Path | None = None) -> dict:
    path = Path(path or DEFAULT_BENCHMARK)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


class BenchmarkRunner:
    def __init__(self, agent, settings=SETTINGS) -> None:
        self.agent = agent
        self.settings = settings

    def run(
        self,
        items: list[dict],
        config: str,
        progress=None,
    ) -> Summary:
        results: list[ItemResult] = []
        routed = config == "agentic"
        for item in items:
            answer: Answer = (
                self.agent.answer(item["question"])
                if routed
                else self.agent.answer_unified(item["question"])
            )
            result = score_item(item, answer, routed=routed)
            results.append(result)
            if progress is not None:
                progress(config, item, result, answer)
        return summarise(config, results)

    def run_both(self, items: list[dict], progress=None) -> dict[str, Summary]:
        return {
            "unified": self.run(items, "unified", progress),
            "agentic": self.run(items, "agentic", progress),
        }


def compare(summaries: dict[str, Summary]) -> list[dict[str, str]]:
    """Per-metric comparison with the delta the experiment is looking for."""
    base, test = summaries["unified"], summaries["agentic"]
    metrics = [
        ("page recall", "page_recall", True),
        ("gold modality retrieved", "modality_recall", True),
        ("answer accuracy", "answer_accuracy", True),
        ("faithfulness", "faithfulness", True),
        ("citation validity", "citation_validity", True),
        ("refusal accuracy", "refusal_accuracy", True),
        ("mean latency (ms)", "mean_latency_ms", False),
        ("mean tool calls", "mean_tool_calls", False),
    ]
    rows: list[dict[str, str]] = []
    for label, attr, percent in metrics:
        b, t = getattr(base, attr), getattr(test, attr)
        if percent:
            rows.append(
                {
                    "metric": label,
                    "unified": "%.0f%%" % (b * 100),
                    "agentic": "%.0f%%" % (t * 100),
                    "delta": "%+.0f pp" % ((t - b) * 100),
                    "better": "agentic" if t > b else ("unified" if b > t else "tie"),
                }
            )
        else:
            fmt = "%.0f" if attr.endswith("ms") else "%.1f"
            rows.append(
                {
                    "metric": label,
                    "unified": fmt % b,
                    "agentic": fmt % t,
                    "delta": ("%+.0f" if attr.endswith("ms") else "%+.1f") % (t - b),
                    "better": "unified" if t > b else ("agentic" if b > t else "tie"),
                }
            )
    return rows


def by_modality(summaries: dict[str, Summary]) -> list[dict[str, str]]:
    """Accuracy split by where the answer lives.

    This is the breakdown that actually answers the open question. A gain
    averaged over all questions can hide the fact that the whole gain came from
    one modality - which would change what is worth building next.
    """
    rows: list[dict[str, str]] = []
    modalities = ["text", "table", "figure", "multi"]
    for modality in modalities:
        row: dict[str, str] = {"modality": modality}
        for name in ("unified", "agentic"):
            items = [
                r
                for r in summaries[name].items
                if r.gold_modality == modality and r.expect == "answer"
            ]
            if not items:
                row[name] = "-"
                row["%s_recall" % name] = "-"
                continue
            acc = sum(1 for r in items if r.correct) / len(items)
            rec = sum(1 for r in items if r.page_hit) / len(items)
            row[name] = "%.0f%% (%d/%d)" % (acc * 100, sum(1 for r in items if r.correct), len(items))
            row["%s_recall" % name] = "%.0f%%" % (rec * 100)
        rows.append(row)
    return rows


def routing_report(summary: Summary) -> list[dict[str, str]]:
    """Per-question routing outcome, so mis-routes can be inspected individually."""
    out: list[dict[str, str]] = []
    for r in summary.items:
        if r.expect != "answer":
            continue
        out.append(
            {
                "id": r.item_id,
                "gold modality": r.gold_modality,
                "route taken": r.predicted_route,
                "exact": "yes" if r.route_exact else "no",
                "covers": "yes" if r.route_covers_gold else "no",
                "page hit": "yes" if r.page_hit else "no",
                "answer": "correct" if r.correct else "wrong",
            }
        )
    return out


def results_payload(summaries: dict[str, Summary]) -> dict:
    """The JSON-ready form of a benchmark run, as written to results.json."""
    payload: dict = {
        name: {
            **{k: v for k, v in asdict(summary).items() if k != "items"},
            "items": [asdict(i) for i in summary.items],
        }
        for name, summary in summaries.items()
    }
    payload["comparison"] = compare(summaries)
    payload["by_modality"] = by_modality(summaries)
    return payload


def save_results(summaries: dict[str, Summary], path: Path | None = None) -> Path:
    path = Path(path or (SETTINGS.root / "benchmark" / "results.json"))
    payload = results_payload(summaries)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    return path
