"""Terminal rendering.

The prototype has no frontend, so the terminal is the interface and the record.
Every panel is built to be readable as a screenshot on its own: the pipeline
trace shows which layer did what and how long it took, the evidence panel shows
what the answer was actually built from, and the guardrail panels show which rule
fired rather than just a verdict.

`--record` writes each rendered view to screenshots/ as both SVG and plain text.
"""

from __future__ import annotations

from pathlib import Path

from rich.box import HEAVY_HEAD, ROUNDED, SIMPLE
from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from .config import SETTINGS
from .schema import Answer, ContentType, GuardReport, GuardVerdict

LAYER_STYLE = {
    "safety": "bright_red",
    "agent": "bright_magenta",
    "tools": "bright_cyan",
    "context": "bright_yellow",
    "generation": "bright_green",
}

MODALITY_STYLE = {
    ContentType.TEXT: "cyan",
    ContentType.TABLE: "yellow",
    ContentType.FIGURE: "magenta",
}

VERDICT_STYLE = {
    GuardVerdict.ALLOW: "bold green",
    GuardVerdict.SANITIZE: "bold yellow",
    GuardVerdict.BLOCK: "bold red",
}


class Reporter:
    def __init__(self, record: bool = False, width: int = 118) -> None:
        self.console = Console(width=width, record=record, highlight=False, soft_wrap=False)
        self.record = record
        self._frames: list[str] = []

    # ------------------------------------------------------------------ chrome
    def banner(self, subtitle: str) -> None:
        title = Text()
        title.append("DocuLens", style="bold bright_white")
        title.append("  Multimodal Document Analysis & QA", style="bright_black")
        self.console.print(
            Panel(
                Group(title, Text(subtitle, style="bright_black")),
                box=HEAVY_HEAD,
                border_style="bright_blue",
                padding=(0, 2),
            )
        )

    def section(self, title: str) -> None:
        self.console.print()
        self.console.print(Rule(Text(title, style="bold bright_blue"), style="bright_blue"))

    def note(self, text: str, style: str = "bright_black") -> None:
        self.console.print(Text(text, style=style))

    def warn(self, text: str) -> None:
        self.console.print(Text("! " + text, style="bold yellow"))

    # -------------------------------------------------------------- ingestion
    def ingest_table(self, reports, counts: dict, embedder) -> None:
        table = Table(box=ROUNDED, border_style="bright_black", header_style="bold bright_white")
        table.add_column("document", style="bright_white", no_wrap=True)
        table.add_column("pages", justify="right")
        table.add_column("chars", justify="right")
        table.add_column("text chunks", justify="right", style="cyan")
        table.add_column("tables", justify="right", style="yellow")
        table.add_column("figures", justify="right", style="magenta")
        table.add_column("parse", justify="right", style="bright_black")
        for r in reports:
            table.add_row(
                r.source,
                str(r.pages),
                format(r.characters, ","),
                str(r.text_chunks),
                str(r.tables),
                str(r.figures),
                "%.0f ms" % r.parse_ms,
            )
        table.add_section()
        table.add_row(
            "[bold]total[/bold]",
            str(sum(r.pages for r in reports)),
            format(sum(r.characters for r in reports), ","),
            str(counts.get("text", 0)),
            str(counts.get("table", 0)),
            str(counts.get("figure", 0)),
            "%.0f ms" % sum(r.parse_ms for r in reports),
        )
        self.console.print(table)
        self.console.print(
            Text.assemble(
                ("index  ", "bright_black"),
                ("%d chunks" % counts["total"], "bold bright_white"),
                ("  ->  FAISS IndexFlatIP x %d (unified + one per modality)" % (1 + sum(
                    1 for k in ("text", "table", "figure") if counts.get(k)
                )), "bright_black"),
            )
        )
        detail = "embeddings  %s, %d dimensions" % (embedder.name, embedder.dim)
        if hasattr(embedder, "explained_variance"):
            detail += "  (explained variance %.1f%%)" % (embedder.explained_variance * 100)
        self.console.print(Text(detail, style="bright_black"))

    # ------------------------------------------------------------------- tools
    def tool_manifest(self, registry) -> None:
        table = Table(box=ROUNDED, border_style="bright_black", header_style="bold bright_white")
        table.add_column("tool", style="bold bright_cyan", no_wrap=True)
        table.add_column("required", style="bright_white", no_wrap=True)
        table.add_column("optional", style="bright_black", no_wrap=True)
        table.add_column("description")
        for spec in registry.list_tools():
            schema = spec["input_schema"]
            props = list(schema.get("properties", {}))
            required = schema.get("required", [])
            optional = [p for p in props if p not in required]
            table.add_row(
                spec["name"] + "()",
                ", ".join(required) or "-",
                ", ".join(optional) or "-",
                spec["description"],
            )
        self.console.print(table)

    def tool_calls(self, registry) -> None:
        if not registry.log:
            return
        table = Table(
            box=SIMPLE, border_style="bright_black", header_style="bold bright_cyan", padding=(0, 1)
        )
        table.add_column("#", justify="right", style="bright_black", width=2)
        table.add_column("MCP tool", style="bold bright_cyan", no_wrap=True)
        table.add_column("arguments", style="bright_white")
        table.add_column("took", justify="right", style="bright_black", no_wrap=True)
        table.add_column("result")
        for i, call in enumerate(registry.log, start=1):
            name, args, took, summary = call.as_row()
            table.add_row(
                str(i),
                name,
                args,
                took,
                Text(summary, style="green" if call.ok else "bold red"),
            )
        self.console.print(table)

    # ------------------------------------------------------------------- trace
    def trace(self, answer: Answer) -> None:
        table = Table(
            box=SIMPLE, border_style="bright_black", header_style="bold bright_white", padding=(0, 1)
        )
        table.add_column("#", justify="right", style="bright_black", width=2)
        table.add_column("layer", no_wrap=True)
        table.add_column("stage", style="bold bright_white", no_wrap=True)
        table.add_column("what happened")
        table.add_column("ms", justify="right", style="bright_black", no_wrap=True)
        for i, step in enumerate(answer.trace, start=1):
            table.add_row(
                str(i),
                Text(step.layer, style=LAYER_STYLE.get(step.layer, "white")),
                step.name,
                step.detail,
                "%.1f" % step.duration_ms,
            )
        self.console.print(
            Panel(
                table,
                title="[bold]pipeline trace[/bold]",
                title_align="left",
                border_style="bright_black",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # ---------------------------------------------------------------- routing
    def routing(self, answer: Answer) -> None:
        if answer.route is None:
            return
        route = answer.route
        bars = Table(box=None, show_header=False, padding=(0, 1))
        bars.add_column("modality", style="bright_white", no_wrap=True)
        bars.add_column("bar", no_wrap=True)
        bars.add_column("score", justify="right", style="bright_black", no_wrap=True)
        peak = max(list(route.scores.values()) + [1.0])
        for modality, score in route.scores.items():
            width = int(round(28 * score / peak)) if peak else 0
            style = {"text": "cyan", "table": "yellow", "figure": "magenta"}[modality]
            bars.add_row(
                modality,
                Text("#" * width + "." * (28 - width), style=style),
                "%.2f" % score,
            )
        body = Group(
            Text.assemble(
                ("route  ", "bright_black"),
                (route.route.value, "bold bright_magenta"),
                ("   decided by  ", "bright_black"),
                (route.decided_by, "bright_white"),
            ),
            Text(route.rationale, style="bright_black"),
            Text(""),
            bars,
        )
        self.console.print(
            Panel(
                body,
                title="[bold]query router[/bold]",
                title_align="left",
                border_style="bright_magenta",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # --------------------------------------------------------------- evidence
    def evidence(self, answer: Answer, max_chars: int = 240) -> None:
        if not answer.evidence:
            self.note("no evidence retrieved")
            return
        table = Table(box=SIMPLE, border_style="bright_black", header_style="bold bright_white")
        table.add_column("#", justify="right", style="bright_black", width=2)
        table.add_column("modality", no_wrap=True)
        table.add_column("citation", style="bright_white", no_wrap=True)
        table.add_column("via", style="bright_black", no_wrap=True)
        table.add_column("score", justify="right", style="bright_black", no_wrap=True)
        table.add_column("content")
        for i, e in enumerate(answer.evidence, start=1):
            snippet = " ".join(e.content.split())
            if len(snippet) > max_chars:
                snippet = snippet[: max_chars - 1] + "…"
            flag = " [red](neutralised)[/red]" if e.detail.get("injection_neutralised") else ""
            table.add_row(
                str(i),
                Text(e.content_type.value, style=MODALITY_STYLE[e.content_type]),
                "%s p.%d" % (e.source, e.page_number),
                e.origin,
                "%.3f" % e.score,
                snippet + flag,
            )
        self.console.print(
            Panel(
                table,
                title="[bold]evidence bundle[/bold]",
                title_align="left",
                border_style="bright_black",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # -------------------------------------------------------------- guardrails
    def guardrail(self, title: str, report: GuardReport | None) -> None:
        if report is None:
            return
        head = Text.assemble(
            ("verdict  ", "bright_black"),
            (report.verdict.value.upper(), VERDICT_STYLE[report.verdict]),
        )
        if report.metrics:
            head.append("     ", style="bright_black")
            head.append(
                "  ".join("%s=%s" % (k, _fmt_metric(v)) for k, v in report.metrics.items()),
                style="bright_black",
            )
        rows: list = [head]
        if report.findings:
            table = Table(box=None, show_header=True, header_style="bold bright_black", padding=(0, 1))
            table.add_column("rule", style="bold bright_red", no_wrap=True)
            table.add_column("sev", no_wrap=True)
            table.add_column("detail")
            table.add_column("matched", style="bright_black")
            for f in report.findings:
                table.add_row(
                    f.rule,
                    Text(f.severity, style="red" if f.severity == "high" else "yellow"),
                    f.detail,
                    f.span,
                )
            rows.append(Text(""))
            rows.append(table)
        else:
            rows.append(Text("no findings", style="green"))
        self.console.print(
            Panel(
                Group(*rows),
                title="[bold]%s[/bold]" % title,
                title_align="left",
                border_style=(
                    "green" if report.verdict is GuardVerdict.ALLOW
                    else "yellow" if report.verdict is GuardVerdict.SANITIZE
                    else "red"
                ),
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # ------------------------------------------------------------------ answer
    def answer_panel(self, answer: Answer) -> None:
        body: list = [Text(answer.text, style="bold bright_white" if not answer.refused else "bold yellow")]
        if answer.evidence:
            body.append(Text(""))
            body.append(
                Text.assemble(
                    ("pages consulted  ", "bright_black"),
                    (
                        ", ".join("%s p.%d" % (s, p) for s, p in answer.cited_pages),
                        "bright_cyan",
                    ),
                )
            )
        body.append(
            Text.assemble(
                ("backend  ", "bright_black"),
                (answer.backend, "bright_white"),
                ("     total  ", "bright_black"),
                ("%.0f ms" % answer.latency_ms, "bright_white"),
            )
        )
        self.console.print(
            Panel(
                Group(*body),
                title="[bold]answer[/bold]",
                title_align="left",
                border_style="bright_green" if not answer.refused else "yellow",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    def question(self, text: str) -> None:
        self.console.print()
        self.console.print(
            Panel(
                Text(text, style="bold bright_white"),
                title="[bold]question[/bold]",
                title_align="left",
                border_style="bright_blue",
                box=ROUNDED,
                padding=(0, 1),
            )
        )

    # ------------------------------------------------------------- evaluation
    def comparison(self, rows: list[dict[str, str]]) -> None:
        table = Table(box=ROUNDED, border_style="bright_black", header_style="bold bright_white")
        table.add_column("metric", style="bright_white", no_wrap=True)
        table.add_column("A: unified index", justify="right")
        table.add_column("B: agentic router", justify="right")
        table.add_column("delta", justify="right", style="bold")
        table.add_column("favours", no_wrap=True)
        for row in rows:
            better = row["better"]
            delta_style = (
                "green" if better == "agentic" else "red" if better == "unified" else "bright_black"
            )
            table.add_row(
                row["metric"],
                row["unified"],
                row["agentic"],
                Text(row["delta"], style=delta_style),
                Text(
                    better,
                    style="bold green" if better == "agentic" else
                    "bold red" if better == "unified" else "bright_black",
                ),
            )
        self.console.print(table)

    def modality_breakdown(self, rows: list[dict[str, str]]) -> None:
        table = Table(box=ROUNDED, border_style="bright_black", header_style="bold bright_white")
        table.add_column("answer lives in", style="bright_white", no_wrap=True)
        table.add_column("A: unified", justify="right")
        table.add_column("A: page recall", justify="right", style="bright_black")
        table.add_column("B: agentic", justify="right")
        table.add_column("B: page recall", justify="right", style="bright_black")
        for row in rows:
            style = {"text": "cyan", "table": "yellow", "figure": "magenta", "multi": "green"}
            table.add_row(
                Text(row["modality"], style=style.get(row["modality"], "white")),
                row.get("unified", "-"),
                row.get("unified_recall", "-"),
                row.get("agentic", "-"),
                row.get("agentic_recall", "-"),
            )
        self.console.print(table)

    def routing_table(self, rows: list[dict[str, str]]) -> None:
        table = Table(box=SIMPLE, border_style="bright_black", header_style="bold bright_white")
        table.add_column("id", style="bright_black", no_wrap=True)
        table.add_column("answer lives in", no_wrap=True)
        table.add_column("route chosen", no_wrap=True)
        table.add_column("exact", no_wrap=True)
        table.add_column("gold page retrieved", no_wrap=True)
        table.add_column("answer", no_wrap=True)
        for row in rows:
            table.add_row(
                row["id"],
                row["gold modality"],
                Text(row["route taken"], style="bright_magenta"),
                Text(row["exact"], style="green" if row["exact"] == "yes" else "yellow"),
                Text(row["page hit"], style="green" if row["page hit"] == "yes" else "red"),
                Text(row["answer"], style="green" if row["answer"] == "correct" else "red"),
            )
        self.console.print(table)

    def summary_line(self, summary) -> None:
        self.console.print(
            Text.assemble(
                ("%s  " % summary.config, "bold bright_white"),
                ("%d questions, %d answerable   " % (summary.n, summary.answerable), "bright_black"),
                ("answers %.0f%%  " % (summary.answer_accuracy * 100), "bright_green"),
                ("page recall %.0f%%  " % (summary.page_recall * 100), "bright_cyan"),
                ("routing %.0f%%  " % (summary.route_accuracy * 100), "bright_magenta"),
                ("refusals %.0f%%" % (summary.refusal_accuracy * 100), "bright_yellow"),
            )
        )

    # ----------------------------------------------------------------- capture
    def save(self, name: str) -> list[Path]:
        """Write the accumulated console output as SVG and text."""
        if not self.record:
            return []
        SETTINGS.screenshots_dir.mkdir(parents=True, exist_ok=True)
        svg = SETTINGS.screenshots_dir / ("%s.svg" % name)
        txt = SETTINGS.screenshots_dir / ("%s.txt" % name)
        # Export the text first with clear=False: save_svg consumes the recorded
        # segments, so writing the SVG first leaves the text file empty.
        txt.write_text(self.console.export_text(clear=False, styles=False), encoding="utf-8")
        self.console.save_svg(str(svg), title="DocuLens - %s" % name.replace("_", " "))
        return [svg, txt]


def _fmt_metric(value) -> str:
    if isinstance(value, float):
        return "%.2f" % value if value % 1 else "%d" % value
    return str(value)
