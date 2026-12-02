"""Table agent: retrieve the right table, then actually read it.

Semantic retrieval alone is not enough for a table question. "Which pruning
method has the lowest latency" needs three things after the right table is
found: the column the question is about, the rows it ranges over, and the
comparison it implies. So this agent

  1. ranks tables by query overlap against caption, header and row labels,
  2. resolves the target column by matching query tokens to header names,
  3. resolves target rows by matching query tokens to the label column,
  4. detects an aggregation (min / max / mean / sum / count / difference) and
     computes it over the resolved column,

and returns the answer it derived together with the table itself, so the
generator has both the conclusion and the data behind it.
"""

from __future__ import annotations

import re

from ..config import SETTINGS
from ..schema import ContentType, Evidence, TableRecord
from ..text import tokens as _stem_tokens

NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
GENERIC_TABLE = re.compile(r"\b(table|tbl\.?|row|column|cell|specification|spec)\b", re.I)

AGGREGATIONS: list[tuple[str, tuple[str, ...]]] = [
    ("min", ("lowest", "smallest", "minimum", "least", "cheapest", "fastest", "min")),
    ("max", ("highest", "largest", "maximum", "most", "greatest", "biggest", "peak", "max", "worst")),
    ("mean", ("average", "mean", "typical")),
    ("sum", ("total", "sum", "combined", "altogether", "overall")),
    ("count", ("how many", "number of", "count")),
    ("diff", ("difference", "gap", "compared to", "versus", " vs ", "more than", "less than")),
]

STOP = {
    "the", "a", "an", "of", "in", "is", "are", "what", "which", "how", "does", "do", "and", "or",
    "for", "to", "on", "at", "by", "with", "that", "this", "it", "from", "be", "was", "were",
    "according", "report", "document", "table", "value", "values", "give", "me", "tell", "show",
}


def _tokens(text: str) -> set[str]:
    return _stem_tokens(text, STOP)


def _label_tokens(text: str) -> set[str]:
    """Tokenise a header or row label.

    Deliberately does not apply the stop list: a column really can be called
    "Value" or "Total", and dropping those words makes the column unmatchable.
    """
    return _stem_tokens(text, None)


def _as_number(cell: str) -> float | None:
    m = NUM_RE.search(cell.replace(",", ""))
    return float(m.group(0)) if m else None


class TableAgent:
    def __init__(self, corpus, settings=SETTINGS) -> None:
        self.corpus = corpus
        self.settings = settings

    # ------------------------------------------------------------------ public
    def analyse(
        self, query: str, k: int = 2, document_id: str | None = None
    ) -> list[Evidence]:
        tables = self._rank(query, document_id)[:k]
        out: list[Evidence] = []
        for table, score in tables:
            reading = self.read(query, table)
            content = "Table on page %d of %s\nCaption: %s\n%s" % (
                table.page_number,
                table.source,
                table.caption or "(none)",
                table.as_markdown(),
            )
            if reading["derived"]:
                content += "\nDerived from this table: " + reading["derived"]
            out.append(
                Evidence(
                    content=content,
                    document_id=table.document_id,
                    source=table.source,
                    page_number=table.page_number,
                    content_type=ContentType.TABLE,
                    score=score,
                    origin="table_agent",
                    chunk_id=table.table_id,
                    detail=reading,
                )
            )
        return out

    # ------------------------------------------------------------------ rank
    def _rank(self, query: str, document_id: str | None) -> list[tuple[TableRecord, float]]:
        q = _tokens(query)
        scored: list[tuple[TableRecord, float]] = []
        for table in self.corpus.tables_for(document_id):
            header_t = _tokens(" ".join(table.header))
            labels_t = _tokens(" ".join(r[0] for r in table.rows if r))
            caption_t = _tokens(table.caption)
            body_t = _tokens(" ".join(" ".join(r) for r in table.rows))
            if not q:
                score = 0.0
            else:
                score = (
                    0.34 * len(q & header_t) / len(q)
                    + 0.30 * len(q & labels_t) / len(q)
                    + 0.22 * len(q & caption_t) / len(q)
                    + 0.14 * len(q & body_t) / len(q)
                )
            # an explicit "Table 2" reference is worth more than any overlap
            m = re.search(r"\btable\s*(\d+)", query, re.I)
            if m and re.search(r"\btable\s*%s\b" % m.group(1), table.caption, re.I):
                score += 0.5
            scored.append((table, round(score, 4)))
        scored.sort(key=lambda s: -s[1])
        matched = [s for s in scored if s[1] > 0]
        if matched:
            return matched
        # No table relates to the question. Returning the best of a bad set puts
        # an unrelated table into the evidence with a score of zero and lets a
        # reading of it compete with the real answer, so fall back only when the
        # question explicitly asks about a table.
        if GENERIC_TABLE.search(query):
            return scored[:1]
        return []

    # ------------------------------------------------------------------- read
    def read(self, query: str, table: TableRecord) -> dict:
        q_low = query.lower()
        q = _tokens(query)

        col_idx, col_name, col_score = self._match_column(q, table)
        row_idxs = self._match_rows(q, table)
        agg = self._detect_aggregation(q_low)

        derived = ""
        cells: list[dict] = []

        # Direct cell lookups for the rows the question names, across every
        # column it names. A question can ask about two measures at once
        # ("what latency does it reach and what accuracy"), and reporting only
        # the best-matching column silently drops half the question.
        named_cols = self._named_columns(q, table) or (
            [(col_idx, col_name)] if col_idx is not None else []
        )
        if named_cols and row_idxs:
            for ri in row_idxs:
                row = table.rows[ri]
                for ci, cname in named_cols:
                    if ci < len(row):
                        cells.append({"row": row[0], "column": cname, "value": row[ci]})
            if cells and not agg:
                derived = "; ".join(
                    "%s -> %s = %s" % (c["row"], c["column"], c["value"]) for c in cells
                )

        # Aggregation over a column - but only one the question actually named.
        # The fallback column is a guess, and a computed statistic over a guessed
        # column reads as a confident answer while being unrelated to the
        # question: "how many quarters of runway" becomes "4 rows carry a Percent
        # of revenue value", which is true and useless.
        if agg and col_idx is not None and col_score > 0:
            numeric: list[tuple[str, float]] = []
            candidate_rows = [table.rows[i] for i in row_idxs] if row_idxs else table.rows
            for row in candidate_rows:
                if col_idx >= len(row):
                    continue
                val = _as_number(row[col_idx])
                if val is not None:
                    numeric.append((row[0], val))
            # a total row is a summary of the others, not a competitor in a
            # min/max comparison
            if agg in ("min", "max"):
                numeric = [n for n in numeric if n[0].strip().lower() not in ("total", "sum", "all")] or numeric
            if len(numeric) == 1:
                # Aggregating one value is a lookup. This is the common case for a
                # question like "what was the total operating expense": the word
                # "total" reads as an aggregation but actually names a row.
                # When the question named several columns, report all of them -
                # collapsing to the single best column would answer half of
                # "what latency does it reach and what accuracy does it peak at".
                if len(named_cols) > 1 and cells:
                    derived = "; ".join(
                        "%s -> %s = %s" % (c["row"], c["column"], c["value"]) for c in cells
                    )
                else:
                    label, val = numeric[0]
                    derived = "%s -> %s = %g" % (label, col_name, val)
                agg = "lookup"
            elif numeric:
                derived = self._apply(agg, numeric, col_name)

        # Only summarise a column when the question actually pointed at it.
        # Dumping a column the question never named reads as an answer and is
        # not one; the table itself is already in the evidence either way.
        if not derived and col_idx is not None and not row_idxs and col_score > 0:
            derived = "column %r spans values %s" % (
                col_name,
                ", ".join(
                    "%s=%s" % (r[0], r[col_idx]) for r in table.rows[:6] if col_idx < len(r)
                ),
            )

        return {
            "table_id": table.table_id,
            "caption": table.caption,
            "column": col_name,
            "column_confidence": round(col_score, 3),
            "rows_matched": [table.rows[i][0] for i in row_idxs],
            "aggregation": agg or "lookup",
            "cells": cells,
            "derived": derived,
        }

    # -------------------------------------------------------------- internals
    def _match_column(self, q: set[str], table: TableRecord) -> tuple[int | None, str, float]:
        # Column 0 is the row-label axis, not a value column. A question like
        # "which method has the lowest latency" names both the axis ("method")
        # and the measure ("latency"); without this exclusion the short label
        # column wins on normalised overlap and the comparison is run over the
        # method names instead of the latencies.
        best: tuple[int | None, str, float] = (None, "", 0.0)
        numeric_cols = self._numeric_columns(table)
        for j, name in enumerate(table.header):
            if j == 0:
                continue
            ht = _label_tokens(name)
            if not ht:
                continue
            overlap = len(q & ht) / len(ht)
            # a measure named in the question is worth more if the column really
            # holds numbers
            if j in numeric_cols:
                overlap *= 1.15
            if overlap > best[2]:
                best = (j, name, min(overlap, 1.0))
        if best[0] is None and len(table.header) > 1:
            # No column named in the question: fall back to the rightmost column
            # that is genuinely numeric. "Numeric" means most of its cells are
            # numbers - a free-text notes column containing one stray "3.6 V"
            # is not the column being compared.
            for j in sorted(self._numeric_columns(table), reverse=True):
                return j, table.header[j], 0.0
        return best

    @staticmethod
    def _named_columns(q: set[str], table: TableRecord) -> list[tuple[int, str]]:
        """Every value column the question mentions, left to right."""
        out: list[tuple[int, str]] = []
        for j, name in enumerate(table.header):
            if j == 0:
                continue
            ht = _label_tokens(name)
            if ht and q & ht:
                out.append((j, name))
        return out

    @staticmethod
    def _numeric_columns(table: TableRecord) -> set[int]:
        """Columns that are genuinely numeric.

        "Numeric" means most cells parse as numbers. A free-text notes column
        that happens to contain one "3.6 V" is not a column you can compare.
        """
        out: set[int] = set()
        for j in range(1, len(table.header)):
            cells = [r[j] for r in table.rows if j < len(r) and r[j].strip()]
            if not cells:
                continue
            numeric = sum(1 for c in cells if _as_number(c) is not None)
            if numeric >= max(2, int(len(cells) * 0.7)):
                out.add(j)
        return out

    def _match_rows(self, q: set[str], table: TableRecord) -> list[int]:
        matched: list[tuple[int, float]] = []
        for i, row in enumerate(table.rows):
            if not row:
                continue
            rt = _label_tokens(row[0])
            if not rt:
                continue
            hit = len(q & rt)
            if not hit:
                continue
            # Score by how much of the label the question accounts for, but
            # require a real term in common - a one-token accidental overlap on a
            # two-word label ("Idle current" for a question about burst current)
            # should not count as naming that row.
            overlap = hit / len(rt)
            if overlap >= 0.99 or (hit >= 2 and overlap >= 0.5):
                matched.append((i, overlap))
        matched.sort(key=lambda m: -m[1])
        return [i for i, _s in matched[:4]]

    def _detect_aggregation(self, q_low: str) -> str | None:
        for name, words in AGGREGATIONS:
            if any(w in q_low for w in words):
                return name
        return None

    def _apply(self, agg: str, numeric: list[tuple[str, float]], col_name: str) -> str:
        if agg == "min":
            label, val = min(numeric, key=lambda n: n[1])
            return "lowest %s is %g (%s)" % (col_name, val, label)
        if agg == "max":
            label, val = max(numeric, key=lambda n: n[1])
            return "highest %s is %g (%s)" % (col_name, val, label)
        if agg == "mean":
            avg = sum(v for _l, v in numeric) / len(numeric)
            return "mean %s across %d rows is %.2f" % (col_name, len(numeric), avg)
        if agg == "sum":
            return "sum of %s across %d rows is %g" % (
                col_name,
                len(numeric),
                sum(v for _l, v in numeric),
            )
        if agg == "count":
            return "%d rows carry a %s value" % (len(numeric), col_name)
        if agg == "diff" and len(numeric) >= 2:
            (l1, v1), (l2, v2) = numeric[0], numeric[1]
            return "difference in %s between %s (%g) and %s (%g) is %g" % (
                col_name, l1, v1, l2, v2, abs(v1 - v2),
            )
        return ""
