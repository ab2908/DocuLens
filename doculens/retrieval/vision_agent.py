"""Vision agent: answer questions about figures, charts and diagrams.

Two paths, same interface.

`describe_offline` reads a chart from what the PDF already tells us. A vector
chart is not an opaque picture: its tick labels, legend entries and data labels
are real text at known positions, which the parser has already bucketed. From
those we can pair categories with values, recover the series, and compute the
things a figure question usually asks for - the peak, where it occurs, the
direction of the trend after it, the largest category. This runs with no model
and no network, and on a chart with data labels it is more accurate than a
vision model reading pixels, because the numbers are exact rather than
estimated from bar heights.

`describe_with_vlm` sends the rendered crop to a vision-language model, which is
what a scanned page or a chart without data labels needs. It is used whenever a
multimodal backend is configured.

Both return the same structured reading, so the generator does not care which
one produced it.
"""

from __future__ import annotations

import re

from ..config import SETTINGS
from ..schema import ContentType, Evidence, FigureRecord
from ..text import tokens as _stem_tokens

NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
GENERIC_FIGURE = re.compile(
    r"\b(figure|fig\.?|chart|graph|plot|diagram|image|curve|axis|legend)\b", re.I
)

STOP = {
    "the", "a", "an", "of", "in", "is", "are", "what", "which", "how", "does", "do", "and", "or",
    "for", "to", "on", "at", "by", "with", "that", "this", "it", "from", "be", "was", "were",
    "according", "figure", "fig", "chart", "graph", "plot", "shown", "show", "shows", "diagram",
}


def _tokens(text: str) -> set[str]:
    return _stem_tokens(text, STOP)


def _numeric(values: list[str]) -> list[float]:
    return [float(v) for v in values if NUM.match(v.strip())]


class VisionAgent:
    def __init__(self, corpus, llm=None, settings=SETTINGS) -> None:
        self.corpus = corpus
        self.llm = llm
        self.settings = settings

    # ----------------------------------------------------------------- public
    def analyse(
        self, query: str, k: int = 1, document_id: str | None = None
    ) -> list[Evidence]:
        ranked = self._rank(query, document_id)[:k]
        out: list[Evidence] = []
        for fig, score in ranked:
            reading = self.read(query, fig)
            lines = [
                "Figure on page %d of %s" % (fig.page_number, fig.source),
                "Caption: %s" % (fig.caption or "(none)"),
            ]
            if reading.get("axes"):
                lines.append("Axes: %s" % reading["axes"])
            if reading.get("series_text"):
                lines.append("Data read from the figure: %s" % reading["series_text"])
            if reading.get("observations"):
                lines.append("Observations: " + " ".join(reading["observations"]))
            out.append(
                Evidence(
                    content="\n".join(lines),
                    document_id=fig.document_id,
                    source=fig.source,
                    page_number=fig.page_number,
                    content_type=ContentType.FIGURE,
                    score=score,
                    origin="vision_agent",
                    chunk_id=fig.figure_id,
                    detail=reading,
                )
            )
        return out

    def read(self, query: str, fig: FigureRecord) -> dict:
        if self.llm is not None and getattr(self.llm, "supports_vision", False) and fig.image_path:
            vlm = self.describe_with_vlm(query, fig)
            if vlm:
                return vlm
        return self.describe_offline(query, fig)

    # ------------------------------------------------------------------- rank
    def _rank(self, query: str, document_id: str | None) -> list[tuple[FigureRecord, float]]:
        q = _tokens(query)
        scored: list[tuple[FigureRecord, float]] = []
        for fig in self.corpus.figures_for(document_id):
            cap_t = _tokens(fig.caption)
            lab_t = _tokens(" ".join(fig.inner_text))
            ax_t = _tokens(" ".join(fig.elements.get("axis_labels", []) + fig.elements.get("above", [])))
            score = 0.0
            if q:
                score = (
                    0.46 * len(q & cap_t) / len(q)
                    + 0.30 * len(q & lab_t) / len(q)
                    + 0.24 * len(q & ax_t) / len(q)
                )
            m = re.search(r"\b(?:figure|fig\.?)\s*(\d+)", query, re.I)
            if m and re.search(r"\b(?:figure|fig\.?)\s*%s\b" % m.group(1), fig.caption, re.I):
                score += 0.5
            scored.append((fig, round(score, 4)))
        scored.sort(key=lambda s: -s[1])
        matched = [s for s in scored if s[1] > 0]
        if matched:
            return matched
        # Nothing in the corpus' figures relates to this question. Returning the
        # best of a bad set would put an unrelated chart into the evidence bundle
        # with a score of zero, and a reading of that chart then competes with
        # the real answer. Only fall back when the question explicitly asks about
        # a figure, in which case the user has told us to look at one.
        if GENERIC_FIGURE.search(query):
            return scored[:1]
        return []

    # ---------------------------------------------------------------- offline
    def describe_offline(self, query: str, fig: FigureRecord) -> dict:
        el = fig.elements or {}
        x_ticks = [t for t in el.get("x_ticks", []) if t.strip()]
        data_labels = el.get("inside", [])
        values = _numeric(data_labels)
        legend = [t for t in el.get("above", []) if not NUM.match(t.strip())]
        y_axis = next((t for t in legend if "(" in t or "%" in t), "")
        x_axis = " ".join(el.get("axis_labels", []))

        series: dict[str, list[float]] = {}
        observations: list[str] = []

        if x_ticks and values:
            n_series = max(1, len(values) // len(x_ticks)) if len(values) >= len(x_ticks) else 1
            if n_series * len(x_ticks) == len(values):
                if n_series == 1:
                    # With one series there is no legend to name it, and any
                    # stray annotation on the plot would be a misleading name -
                    # the y-axis label is what the values actually are.
                    names = [y_axis or "value"]
                else:
                    names = [n for n in legend if n != y_axis][:n_series]
                    while len(names) < n_series:
                        names.append("series %d" % (len(names) + 1))
                # labels were read left to right, so consecutive values at the
                # same x belong to different series
                for s in range(n_series):
                    series[names[s]] = [values[i * n_series + s] for i in range(len(x_ticks))]
            else:
                series["value"] = values[: len(x_ticks)]

        # Only assert what the question actually asked about. A chart of revenue
        # by region can report which region is largest; it cannot report which
        # grew fastest, and volunteering "peaks at North America" for a question
        # about growth is a confident answer to a different question.
        wants = self._wanted_observations(query)
        named = self._named_categories(query, x_ticks)
        # When the question names a series ("when does structured pruning
        # peak"), observations about the other series answer a different
        # question - and the generator keeps only the first one it sees.
        named_series = self._named_series(query, list(series))
        for name, vals in series.items():
            if named_series and name not in named_series:
                continue
            if len(vals) < 2:
                continue
            # A question that names a category on the axis is asking for that
            # category's value, which is a lookup rather than a claim about the
            # shape of the series.
            for idx, tick in named:
                if idx < len(vals):
                    observations.append(
                        "at %s = %s, %s is %g;" % (x_axis or "x", tick, name, vals[idx])
                    )
            peak_i = max(range(len(vals)), key=lambda i: vals[i])
            low_i = min(range(len(vals)), key=lambda i: vals[i])
            if "max" in wants:
                observations.append(
                    "%s peaks at %g where %s = %s;"
                    % (name, vals[peak_i], x_axis or "x", x_ticks[peak_i])
                )
            if "min" in wants:
                observations.append(
                    "%s is lowest at %g where %s = %s;"
                    % (name, vals[low_i], x_axis or "x", x_ticks[low_i])
                )
            if "trend" in wants and peak_i < len(vals) - 1:
                after = vals[-1] - vals[peak_i]
                direction = "falls" if after < 0 else "rises"
                observations.append(
                    "%s peaks at %g (%s = %s) and then %s to %g by %s, a change of %+.1f;"
                    % (
                        name, vals[peak_i], x_axis or "x", x_ticks[peak_i],
                        direction, vals[-1], x_ticks[-1], after,
                    )
                )

        series_text = "; ".join(
            "%s: %s" % (name, ", ".join("%s=%g" % (x, v) for x, v in zip(x_ticks, vals)))
            for name, vals in series.items()
        )

        axes = ""
        if x_axis or y_axis:
            axes = "x = %s, y = %s" % (x_axis or "unlabelled", y_axis or "unlabelled")

        return {
            "figure_id": fig.figure_id,
            "read_by": "offline_figure_reader",
            "kind": fig.kind,
            "caption": fig.caption,
            "axes": axes,
            "categories": x_ticks,
            "series": series,
            "series_text": series_text,
            "observations": observations,
            "image_path": fig.image_path,
            "n_labels": len(fig.inner_text),
        }

    @staticmethod
    def _named_series(query: str, names: list[str]) -> set[str]:
        """Series whose full legend name appears in the question.

        Only meaningful with more than one series; a lone series is named after
        the y-axis, and the question need not repeat it.
        """
        if len(names) < 2:
            return set()
        q = _tokens(query)
        return {n for n in names if _tokens(n) and _tokens(n) <= q}

    @staticmethod
    def _named_categories(query: str, x_ticks: list[str]) -> list[tuple[int, str]]:
        """Axis categories the question mentions by name."""
        q = query.lower()
        out: list[tuple[int, str]] = []
        for i, tick in enumerate(x_ticks):
            label = tick.strip().lower()
            if len(label) < 3 or NUM.match(label):
                continue
            if re.search(r"\b%s\b" % re.escape(label), q):
                out.append((i, tick))
        return out

    @staticmethod
    def _wanted_observations(query: str) -> set[str]:
        """Which claims about a series the question licenses.

        "Fastest" and "growth" are deliberately absent: a chart of levels says
        nothing about rates of change, so those questions get the plotted values
        and nothing asserted on top of them.
        """
        q = query.lower()
        wants: set[str] = set()
        if re.search(r"\b(highest|largest|biggest|most|maximum|max|peak|peaks|peaked|worst|top)\b", q):
            wants.add("max")
        if re.search(r"\b(lowest|smallest|least|minimum|min|best|cheapest|quietest)\b", q):
            wants.add("min")
        if re.search(
            r"\b(trend|after|before|decreas\w+|increas\w+|declin\w+|ris\w+|fall\w+|drop\w+|"
            r"chang\w+|over time|why)\b",
            q,
        ):
            wants.add("trend")
        return wants

    # -------------------------------------------------------------------- VLM
    def describe_with_vlm(self, query: str, fig: FigureRecord) -> dict | None:
        """Send the rendered crop to a vision-language model.

        The structured reading is passed alongside the image rather than instead
        of it: the exact labels keep the model from misreading a value off a bar
        height, and the image lets it answer about things the labels do not say,
        such as the shape of a curve or the content of a diagram.
        """
        offline = self.describe_offline(query, fig)
        try:
            described = self.llm.describe_image(
                image_path=fig.image_path,
                question=query,
                context="Caption: %s\nLabels extracted from the figure: %s"
                % (fig.caption, offline.get("series_text") or ", ".join(fig.inner_text)),
            )
        except Exception as exc:  # a vision failure must not break the pipeline
            offline["vlm_error"] = str(exc)[:200]
            return offline
        if not described:
            return offline
        offline["read_by"] = "vlm:%s" % getattr(self.llm, "name", "unknown")
        offline["observations"] = [described.strip()]
        return offline
