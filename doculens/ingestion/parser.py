"""Document layer: turn a PDF into text blocks, tables and figures.

This is the part most "chat with your PDF" tools skip. Three extractors run per
page:

  text     text blocks with their bounding boxes, minus anything that sits
           inside a detected table or figure, so the same content is not
           indexed twice under two modalities
  tables   detected from ruling lines. Horizontal and vertical strokes that
           share a bounding box form a grid; cells are read back by clipping
           the text to each grid cell. A chart has horizontal gridlines but
           only one vertical stroke (its y-axis), which is what separates a
           real table from a plot. PyMuPDF's own find_tables() is consulted as
           a second opinion for whitespace-aligned tables with no ruling.
  figures  raster images, plus clusters of vector drawing operations. For each
           figure we keep the caption, the text drawn inside the figure region
           (axis ticks, legend entries, data labels - real signal a vision
           model would otherwise have to infer from pixels) and a rendered
           crop for the vision model.

Everything carries document_id / page_number / bounding_box so that an answer
can be traced back to a page.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import fitz

from ..config import SETTINGS
from ..schema import FigureRecord, TableRecord

TABLE_CAPTION_RE = re.compile(r"^\s*(table|tbl\.?)\s*\d+", re.I)
FIGURE_CAPTION_RE = re.compile(r"^\s*(figure|fig\.?|chart|diagram|plot)\s*\d+", re.I)


@dataclass
class TextBlock:
    text: str
    bbox: tuple[float, float, float, float]
    page_number: int

    @property
    def rect(self) -> fitz.Rect:
        return fitz.Rect(self.bbox)


@dataclass
class PageContent:
    page_number: int
    width: float
    height: float
    blocks: list[TextBlock] = field(default_factory=list)
    raw_text: str = ""

    @property
    def body_text(self) -> str:
        return "\n".join(b.text for b in self.blocks)


@dataclass
class ParsedDocument:
    document_id: str
    source: str
    path: str
    page_count: int
    pages: list[PageContent]
    tables: list[TableRecord]
    figures: list[FigureRecord]
    metadata: dict[str, Any]

    def stats(self) -> dict[str, int]:
        return {
            "pages": self.page_count,
            "text_blocks": sum(len(p.blocks) for p in self.pages),
            "tables": len(self.tables),
            "figures": len(self.figures),
            "characters": sum(len(p.raw_text) for p in self.pages),
        }


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def _rects_overlap(a: fitz.Rect, b: fitz.Rect, min_frac: float = 0.55) -> bool:
    inter = a & b
    if inter.is_empty or a.get_area() <= 0:
        return False
    return inter.get_area() / a.get_area() >= min_frac


def _merge_rects(rects: list[fitz.Rect], gap: float = 15.0) -> list[fitz.Rect]:
    """Agglomerate rectangles that sit within `gap` points of each other."""
    groups: list[fitz.Rect] = []
    for r in rects:
        r = fitz.Rect(r)
        merged = True
        while merged:
            merged = False
            for i, g in enumerate(groups):
                probe = fitz.Rect(g)
                probe.x0 -= gap
                probe.y0 -= gap
                probe.x1 += gap
                probe.y1 += gap
                if probe.intersects(r):
                    r = r | g
                    groups.pop(i)
                    merged = True
                    break
        groups.append(r)
    return groups


def _cluster(values: Iterable[float], tol: float = 2.0) -> list[float]:
    """Collapse near-equal coordinates into representative positions."""
    out: list[float] = []
    for v in sorted(values):
        if out and abs(v - out[-1]) <= tol:
            continue
        out.append(v)
    return out


def _split_bands(sorted_vals: list[float]) -> list[list[float]]:
    """Split sorted coordinates wherever the gap is far larger than the local
    row pitch, so a page rule far above a table is not read as its first row."""
    if len(sorted_vals) < 2:
        return [sorted_vals]
    gaps = [b - a for a, b in zip(sorted_vals, sorted_vals[1:])]
    pitch = min(g for g in gaps if g > 0.5) if any(g > 0.5 for g in gaps) else 1.0
    threshold = max(25.0, pitch * 2.5)
    bands: list[list[float]] = [[sorted_vals[0]]]
    for prev, cur in zip(sorted_vals, sorted_vals[1:]):
        if cur - prev > threshold:
            bands.append([cur])
        else:
            bands[-1].append(cur)
    return bands


# --------------------------------------------------------------------------- #
# parser
# --------------------------------------------------------------------------- #
MATH_DIGIT = re.compile("[\U0001D7CE-\U0001D7FF]")


def _nfkc(text: str) -> str:
    """Fold compatibility characters to their plain form.

    Word and LaTeX exports often typeset numbers in equations with the Unicode
    mathematical alphanumerics (bold "0.72" is U+1D7CE...), and body text with
    ligatures (U+FB01 "fi"). They render like the plain characters but never
    match a query that uses them, so search and answer checking both miss.
    """
    if not text or text.isascii():
        return text
    out = unicodedata.normalize("NFKC", text)
    if MATH_DIGIT.search(text):
        # equation editors space out the decimal point of a math-typeset
        # number ("0. 72"); rejoin it, only in text that had math digits
        out = re.sub(r"(\d)\s*\.\s+(\d)", r"\1.\2", out)
    return out


def _normalise(pages, tables, figures) -> None:
    for page in pages:
        page.raw_text = _nfkc(page.raw_text)
        for b in page.blocks:
            b.text = _nfkc(b.text)
    for t in tables:
        t.caption = _nfkc(t.caption)
        t.header = [_nfkc(c) for c in t.header]
        t.rows = [[_nfkc(c) for c in r] for r in t.rows]
    for f in figures:
        f.caption = _nfkc(f.caption)
        f.inner_text = [_nfkc(x) for x in f.inner_text]
        f.elements = {k: [_nfkc(x) for x in v] for k, v in (f.elements or {}).items()}


RUNNING_MARGIN = 0.1  # top and bottom tenth of the page


def _drop_running_lines(pages) -> None:
    """Remove running headers and footers.

    A block in the top or bottom margin whose text (with digits masked, so
    "Page 3 of 41" matches "Page 4 of 41") recurs on at least half the pages
    is page furniture. Left in, it is the most frequent passage in the index
    and outranks real content for any question that shares its words.
    """
    if len(pages) < 3:
        return

    def key(text: str) -> str:
        return re.sub(r"\d+", "#", " ".join(text.lower().split()))

    def in_margin(page, b) -> bool:
        return b.bbox[3] <= page.height * RUNNING_MARGIN or b.bbox[1] >= page.height * (1 - RUNNING_MARGIN)

    counts: dict[str, int] = {}
    for page in pages:
        for k in {key(b.text) for b in page.blocks if in_margin(page, b)}:
            counts[k] = counts.get(k, 0) + 1
    running = {k for k, n in counts.items() if n >= max(3, len(pages) // 2)}
    if not running:
        return
    for page in pages:
        page.blocks = [b for b in page.blocks if not (in_margin(page, b) and key(b.text) in running)]


PROSE_LINE_WORDS = 6  # a line with this many words is running text, not a label


def _prose_lines(page: fitz.Page) -> list[tuple[fitz.Rect, int]]:
    """(bbox, word count) of every text line long enough to be running text.

    Figure labels, axis ticks and legend entries are short; sentences are not.
    That is what tells a diagram apart from a styled box of prose, which in
    real documents (shaded panels, callouts, page backgrounds) is drawn with
    the same vector primitives as a chart.
    """
    lines: dict[tuple[int, int], list] = {}
    for w in page.get_text("words"):
        lines.setdefault((w[5], w[6]), []).append(w)
    out = []
    for words in lines.values():
        if len(words) >= PROSE_LINE_WORDS:
            r = fitz.Rect(words[0][:4])
            for w in words[1:]:
                r |= fitz.Rect(w[:4])
            out.append((r, len(words)))
    return out


def _prose_words(rect: fitz.Rect, prose: list[tuple[fitz.Rect, int]]) -> int:
    return sum(n for r, n in prose if rect.contains(fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)))


class PDFParser:
    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings

    # ------------------------------------------------------------------ main
    def parse(self, path: str | Path) -> ParsedDocument:
        path = Path(path)
        doc = fitz.open(path)
        document_id = re.sub(r"[^a-z0-9]+", "_", path.stem.lower()).strip("_")

        pages: list[PageContent] = []
        tables: list[TableRecord] = []
        figures: list[FigureRecord] = []

        for pno in range(doc.page_count):
            page = doc[pno]
            page_number = pno + 1

            lines = self._ruling_lines(page)
            page_tables = self._tables_from_grid(page, page_number, document_id, lines)
            # Tables the finder sees as filled text grids are claimed before
            # figure detection: real documents draw table cells as filled
            # rectangles, which would otherwise cluster into a "figure".
            grids = self._tables_from_finder(page, page_number, document_id, page_tables, [])
            page_figures = self._figures(page, page_number, document_id, page_tables + grids)
            page_tables += [
                t
                for t in grids
                if not any(
                    _rects_overlap(fitz.Rect(t.bounding_box), fitz.Rect(f.bounding_box), 0.3)
                    for f in page_figures
                )
            ]

            # captions are attached after both extractors have run, so a caption
            # is never claimed by two different objects
            self._attach_captions(page, page_tables, page_figures)

            blocks = self._text_blocks(page, page_number, page_tables, page_figures)
            pages.append(
                PageContent(
                    page_number=page_number,
                    width=page.rect.width,
                    height=page.rect.height,
                    blocks=blocks,
                    raw_text=page.get_text("text"),
                )
            )
            for rec in page_tables:
                rec.source = path.name
            for rec in page_figures:
                rec.source = path.name
            tables.extend(page_tables)
            figures.extend(page_figures)

        _drop_running_lines(pages)
        _normalise(pages, tables, figures)

        meta = dict(doc.metadata or {})
        meta["page_count"] = doc.page_count
        meta["file_size_kb"] = round(path.stat().st_size / 1024, 1)
        doc.close()

        return ParsedDocument(
            document_id=document_id,
            source=path.name,
            path=str(path),
            page_count=len(pages),
            pages=pages,
            tables=tables,
            figures=figures,
            metadata=meta,
        )

    # ------------------------------------------------------------- ruling map
    def _ruling_lines(self, page: fitz.Page) -> dict[str, list[tuple[float, float, float]]]:
        """Collect axis-aligned strokes as (fixed_coord, start, end) tuples."""
        horiz: list[tuple[float, float, float]] = []
        vert: list[tuple[float, float, float]] = []
        for drawing in page.get_drawings():
            for op in drawing["items"]:
                if op[0] == "l":
                    p1, p2 = op[1], op[2]
                    if abs(p1.y - p2.y) < 0.8 and abs(p1.x - p2.x) > 4:
                        horiz.append((p1.y, min(p1.x, p2.x), max(p1.x, p2.x)))
                    elif abs(p1.x - p2.x) < 0.8 and abs(p1.y - p2.y) > 4:
                        vert.append((p1.x, min(p1.y, p2.y), max(p1.y, p2.y)))
                elif op[0] == "re":
                    r = fitz.Rect(op[1])
                    if r.width > 4 and r.height < 0.9:
                        horiz.append((r.y0, r.x0, r.x1))
                    elif r.height > 4 and r.width < 0.9:
                        vert.append((r.x0, r.y0, r.y1))
        return {"h": horiz, "v": vert}

    def _tables_from_grid(
        self,
        page: fitz.Page,
        page_number: int,
        document_id: str,
        lines: dict[str, list[tuple[float, float, float]]],
        tol: float = 2.5,
    ) -> list[TableRecord]:
        """Reconstruct tables from complete ruling grids.

        A grid needs at least three horizontal rules spanning the same x range
        (header rule, one row separator, closing rule) and at least two vertical
        rules spanning the same y range. That second condition is what rejects
        charts, which have horizontal gridlines but a single vertical axis.
        """
        records: list[TableRecord] = []

        # group horizontal rules that share a span
        spans: dict[tuple[float, float], list[float]] = {}
        for y, x0, x1 in lines["h"]:
            key = None
            for k in spans:
                if abs(k[0] - x0) <= tol and abs(k[1] - x1) <= tol:
                    key = k
                    break
            spans.setdefault(key or (x0, x1), []).append(y)

        for (x0, x1), all_ys in spans.items():
            # A page rule and a table can share an x-span, so split the rules of
            # one span into vertically contiguous bands and test each band.
            for ys in _split_bands(_cluster(all_ys, tol)):
                if len(ys) < 3:
                    continue
                y0, y1 = ys[0], ys[-1]
                xs = _cluster(
                    [
                        x
                        for x, vy0, vy1 in lines["v"]
                        if vy0 <= y0 + tol * 2 and vy1 >= y1 - tol * 2 and x0 - tol <= x <= x1 + tol
                    ],
                    tol,
                )
                if len(xs) < 2:
                    continue  # one vertical stroke means a chart axis, not a grid
                if xs[0] - x0 > tol * 3:
                    xs.insert(0, x0)
                if x1 - xs[-1] > tol * 3:
                    xs.append(x1)
                if len(xs) < 3:
                    continue

                grid = self._read_grid(page, xs, ys)
                if not grid or len(grid) < 2:
                    continue
                header = [c or ("col%d" % i) for i, c in enumerate(grid[0], 1)]
                rows = [r for r in grid[1:] if any(c.strip() for c in r)]
                if not rows:
                    continue
                records.append(
                    TableRecord(
                        table_id="%s_p%d_t%d" % (document_id, page_number, len(records) + 1),
                        document_id=document_id,
                        page_number=page_number,
                        caption="",
                        header=header,
                        rows=rows,
                        bounding_box=(x0, y0, x1, y1),
                    )
                )
        return records

    def _read_grid(self, page: fitz.Page, xs: list[float], ys: list[float]) -> list[list[str]]:
        grid: list[list[str]] = []
        for i in range(len(ys) - 1):
            row: list[str] = []
            for j in range(len(xs) - 1):
                cell = fitz.Rect(xs[j] + 1.2, ys[i] + 1.2, xs[j + 1] - 1.2, ys[i + 1] - 1.2)
                if cell.is_empty:
                    row.append("")
                    continue
                words = page.get_text("words", clip=cell)
                row.append(" ".join(w[4] for w in words).strip())
            grid.append(row)
        return grid

    def _tables_from_finder(
        self,
        page: fitz.Page,
        page_number: int,
        document_id: str,
        found: list[TableRecord],
        figures: list[FigureRecord],
    ) -> list[TableRecord]:
        """Second opinion for unruled tables, filtered against what we already
        have and against figure regions (the finder otherwise reports chart
        gridlines as tables)."""
        extra: list[TableRecord] = []
        try:
            tabs = page.find_tables()
        except Exception:
            return extra
        claimed = [fitz.Rect(t.bounding_box) for t in found if t.bounding_box]
        fig_rects = [fitz.Rect(f.bounding_box) for f in figures]
        for t in getattr(tabs, "tables", []):
            rect = fitz.Rect(t.bbox)
            if any(_rects_overlap(rect, c, 0.3) for c in claimed):
                continue
            if any(_rects_overlap(rect, f, 0.3) for f in fig_rects):
                continue
            data = self._finder_cells(page, t)
            if data is None:
                continue
            if len(data) < 2 or len(data[0]) < 2:
                continue
            # a row of mostly-empty cells next to one number is a chart artefact
            filled = sum(1 for r in data for c in r if c)
            if filled < len(data) * len(data[0]) * 0.4:
                continue
            header = [c or ("col%d" % i) for i, c in enumerate(data[0], 1)]
            extra.append(
                TableRecord(
                    table_id="%s_p%d_t%d" % (document_id, page_number, len(found) + len(extra) + 1),
                    document_id=document_id,
                    page_number=page_number,
                    caption="",
                    header=header,
                    rows=data[1:],
                    bounding_box=tuple(rect),
                )
            )
        return extra

    @staticmethod
    def _finder_cells(page: fitz.Page, table) -> list[list[str]] | None:
        """Cell text of a table the finder found, read by cell position.

        The finder's own text extraction drops inter-word spaces on PDFs that
        place words by absolute position ("Factsarestoredasfields"), so words
        are collected per cell from the page instead. Columns the finder split
        off a cell's border or shading come back empty in every row, or empty
        exactly where their neighbour is filled; those are merged back.
        """
        try:
            rows = table.rows
        except Exception:
            return None
        words = page.get_text("words")
        grid: list[list[str]] = []
        for row in rows:
            out = []
            for cell in row.cells:
                if cell is None:
                    out.append("")
                    continue
                r = fitz.Rect(cell)
                inside = [
                    w for w in words
                    if r.contains(fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2))
                ]
                inside.sort(key=lambda w: (round(w[1]), w[0]))
                out.append(" ".join(w[4] for w in inside).strip())
            grid.append(out)
        grid = [r for r in grid if any(r)]
        if not grid:
            return None
        # merge column j+1 into j while no row has text in both
        cols = [list(c) for c in zip(*grid)]
        merged: list[list[str]] = [cols[0]] if cols else []
        for col in cols[1:]:
            prev = merged[-1]
            if all(not (a and b) for a, b in zip(prev, col)):
                merged[-1] = [a or b for a, b in zip(prev, col)]
            else:
                merged.append(col)
        out = [list(r) for r in zip(*merged)]
        # a header that wraps onto a second line comes back as a sparse second row
        if len(out) > 2 and sum(1 for c in out[1] if c) * 2 < len(out[1]) and sum(1 for c in out[0] if c) * 2 >= len(out[0]):
            out[0] = [(" ".join(x for x in (a, b) if x)) for a, b in zip(out[0], out[1])]
            del out[1]
        return out

    # ---------------------------------------------------------------- figures
    def _figures(
        self,
        page: fitz.Page,
        page_number: int,
        document_id: str,
        tables: list[TableRecord],
    ) -> list[FigureRecord]:
        table_rects = [fitz.Rect(t.bounding_box) for t in tables if t.bounding_box]
        candidates: list[tuple[fitz.Rect, str]] = []

        # raster images
        try:
            for info in page.get_image_info(xrefs=True):
                r = fitz.Rect(info["bbox"])
                if r.get_area() >= self.settings.figure_min_area:
                    candidates.append((r, "raster"))
        except Exception:
            pass

        # Vector drawing clusters. Note that an axis or gridline has zero height,
        # so clusters are filtered on extent rather than area - filtering on area
        # here would throw away almost every stroke a chart is made of.
        prose = _prose_lines(page)
        draw_rects: list[fitz.Rect] = []
        fills = 0
        for drawing in page.get_drawings():
            r = fitz.Rect(drawing["rect"])
            if max(r.width, r.height) < 2.0:
                continue
            if r.width > page.rect.width * 0.92 and r.height < 2:
                continue  # full-width page rules
            if any(_rects_overlap(r, tr, 0.8) for tr in table_rects):
                continue  # cell borders and fills of a table already found
            if r.get_area() > 2000 and _prose_words(r, prose) >= 12:
                continue  # a box around prose: panel, callout, page background
            if drawing.get("fill") is not None and r.get_area() > 40:
                fills += 1
            draw_rects.append(r)
        for cluster in _merge_rects(draw_rects, gap=16.0):
            if cluster.get_area() < self.settings.figure_min_area:
                continue
            if any(_rects_overlap(cluster, tr, 0.5) for tr in table_rects):
                continue
            members = [r for r in draw_rects if cluster.intersects(r)]
            if len(members) < 4:
                continue
            # a plot is a mix of strokes and at least one filled area (plot
            # background, bars, markers); a bare stack of rules is not a figure
            member_fills = sum(1 for r in members if r.get_area() > 40)
            if len(members) < 8 and member_fills == 0:
                continue
            # what a chart or diagram has inside is labels; running text means
            # this is a styled block of prose
            total = len(page.get_text("words", clip=cluster))
            if total >= 20 and _prose_words(cluster, prose) > total * 0.5:
                continue
            candidates.append((cluster, "vector"))

        # de-duplicate overlapping candidates, keeping the larger region
        candidates.sort(key=lambda c: -c[0].get_area())
        kept: list[tuple[fitz.Rect, str]] = []
        for rect, kind in candidates:
            if any(_rects_overlap(rect, k[0], 0.5) for k in kept):
                continue
            kept.append((rect, kind))

        figures: list[FigureRecord] = []
        for idx, (rect, kind) in enumerate(sorted(kept, key=lambda c: c[0].y0), start=1):
            figure_id = "%s_p%d_f%d" % (document_id, page_number, idx)
            inner = self._inner_text(page, rect)
            elements = self._figure_elements(page, rect)
            image_path = self._render(page, rect, figure_id)
            figures.append(
                FigureRecord(
                    figure_id=figure_id,
                    document_id=document_id,
                    page_number=page_number,
                    caption="",
                    inner_text=inner,
                    bounding_box=tuple(rect),
                    image_path=image_path,
                    kind=kind,
                    elements=elements,
                )
            )
        return figures

    def _figure_elements(self, page: fitz.Page, rect: fitz.Rect) -> dict[str, list[str]]:
        """Bucket the text around a plot by where it sits.

        Position is what separates a y-axis tick from a data label: both are
        bare numbers, and only their location says which is which. Reading them
        as one undifferentiated bag would make "240" on the axis and "240" on a
        bar indistinguishable, so they are split geometrically instead.
        """
        pad = 46.0
        clip = fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad) & page.rect
        words = page.get_text("words", clip=clip)
        buckets: dict[str, list[tuple[float, float, str]]] = {
            "y_ticks": [], "x_ticks": [], "inside": [], "above": [], "axis_labels": []
        }
        below: list[tuple[float, float, str]] = []
        for x0, y0, x1, y1, w, *_ in words:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if x1 <= rect.x0 + 1 and rect.y0 - 4 <= cy <= rect.y1 + 4:
                buckets["y_ticks"].append((cy, cx, w))
            elif y0 >= rect.y1 - 1:
                # Anything well below the axis is the caption, which is captured
                # separately as prose; only the tick row and the axis title are
                # part of the figure.
                if cy - rect.y1 <= 30:
                    below.append((cy, cx, w))
            elif y1 <= rect.y0 + 1:
                buckets["above"].append((cy, cx, w))
            else:
                buckets["inside"].append((cy, cx, w))

        # the band of below-plot text nearest the axis is the tick row; anything
        # further down is the axis title
        if below:
            nearest = min(c for c, _x, _w in below)
            for cy, cx, w in below:
                key = "x_ticks" if cy - nearest <= 6 else "axis_labels"
                buckets[key].append((cy, cx, w))

        out: dict[str, list[str]] = {}
        for key, items in buckets.items():
            if key == "inside":
                # Data labels are ordered strictly left to right. Grouping them
                # into rows first would scramble a line chart, whose points sit
                # at a different height at every x position.
                items = sorted(items, key=lambda t: (t[1], t[0]))
            elif key == "x_ticks":
                items = sorted(items, key=lambda t: (round(t[0] / 6), t[1]))
            else:
                items = sorted(items, key=lambda t: (t[0], t[1]))
            out[key] = self._join_adjacent(items)
        return out

    @staticmethod
    def _join_adjacent(items: list[tuple[float, float, str]], gap: float = 34.0) -> list[str]:
        """Rejoin words that belong to one label ("North America", "Dense baseline")."""
        out: list[str] = []
        prev_y = prev_x = None
        for cy, cx, w in items:
            if prev_y is not None and abs(cy - prev_y) < 4 and 0 <= cx - prev_x < gap:
                out[-1] = out[-1] + " " + w
            else:
                out.append(w)
            prev_y, prev_x = cy, cx
        return out

    def _inner_text(self, page: fitz.Page, rect: fitz.Rect, limit: int = 60) -> list[str]:
        """Text drawn inside a figure: axis ticks, legend entries, data labels.

        The clip is padded because a data label sitting on the leftmost point of
        a series straddles the plot boundary and would otherwise be truncated.
        """
        clip = fitz.Rect(rect.x0 - 12, rect.y0 - 12, rect.x1 + 12, rect.y1 + 12) & page.rect
        words = page.get_text("words", clip=clip)
        by_line: dict[tuple[int, int], list[tuple[float, str]]] = {}
        for x0, y0, x1, y1, w, block, line, _no in words:
            by_line.setdefault((block, line), []).append((x0, w))
        out: list[str] = []
        for key in sorted(by_line, key=lambda k: (k[0], k[1])):
            parts = [w for _x, w in sorted(by_line[key])]
            joined = " ".join(parts).strip()
            if joined:
                out.append(joined)
        return out[:limit]

    def _render(self, page: fitz.Page, rect: fitz.Rect, figure_id: str) -> str | None:
        try:
            self.settings.figures_dir.mkdir(parents=True, exist_ok=True)
            out = self.settings.figures_dir / ("%s.png" % figure_id)
            pad = 4.0
            clip = fitz.Rect(rect.x0 - pad, rect.y0 - pad, rect.x1 + pad, rect.y1 + pad) & page.rect
            pix = page.get_pixmap(clip=clip, dpi=self.settings.figure_render_dpi)
            pix.save(out)
            return str(out)
        except Exception:
            return None

    # --------------------------------------------------------------- captions
    def _attach_captions(
        self, page: fitz.Page, tables: list[TableRecord], figures: list[FigureRecord]
    ) -> None:
        blocks = [
            TextBlock(text=b[4].strip(), bbox=(b[0], b[1], b[2], b[3]), page_number=0)
            for b in page.get_text("blocks")
            if isinstance(b[4], str) and b[4].strip()
        ]
        used: set[int] = set()

        def claim(rect: fitz.Rect, pattern: re.Pattern[str]) -> str:
            best: tuple[float, int] | None = None
            for i, blk in enumerate(blocks):
                if i in used:
                    continue
                first = blk.text.strip().split("\n")[0]
                if not pattern.match(first):
                    continue
                br = blk.rect
                # prefer a caption directly below the object, then above
                if br.y0 >= rect.y1 - 4:
                    dist = br.y0 - rect.y1
                elif br.y1 <= rect.y0 + 4:
                    dist = (rect.y0 - br.y1) * 1.6
                else:
                    continue
                if dist > 140:
                    continue
                if best is None or dist < best[0]:
                    best = (dist, i)
            if best is None:
                return ""
            used.add(best[1])
            return " ".join(blocks[best[1]].text.split())

        for t in tables:
            if t.bounding_box:
                t.caption = claim(fitz.Rect(t.bounding_box), TABLE_CAPTION_RE)
        for f in figures:
            f.caption = claim(fitz.Rect(f.bounding_box), FIGURE_CAPTION_RE)

    # ------------------------------------------------------------ text blocks
    def _text_blocks(
        self,
        page: fitz.Page,
        page_number: int,
        tables: list[TableRecord],
        figures: list[FigureRecord],
    ) -> list[TextBlock]:
        skip = [fitz.Rect(t.bounding_box) for t in tables if t.bounding_box]
        skip += [fitz.Rect(f.bounding_box) for f in figures]
        # A figure's axis ticks, axis title and legend sit just outside its
        # drawing cluster, so figures get a grown exclusion zone. Tables do not:
        # their bounding box is exact, and the section heading immediately above
        # a table is ordinary prose that should stay in the text index.
        # Captions are exempted by name rather than geometry - a caption falls
        # inside the grown zone but is the most useful text on the page.
        grown = [
            fitz.Rect(r.x0 - 40, r.y0 - 22, r.x1 + 22, r.y1 + 30)
            for r in (fitz.Rect(f.bounding_box) for f in figures)
        ]
        out: list[TextBlock] = []
        for b in page.get_text("blocks"):
            if not isinstance(b[4], str):
                continue
            text = " ".join(b[4].split())
            if len(text) < 3:
                continue
            if re.fullmatch(r"page \d+", text, re.I):
                continue
            rect = fitz.Rect(b[0], b[1], b[2], b[3])
            if any(_rects_overlap(rect, s, 0.6) for s in skip):
                continue
            is_caption = bool(TABLE_CAPTION_RE.match(text) or FIGURE_CAPTION_RE.match(text))
            if not is_caption and any(_rects_overlap(rect, g, 0.45) for g in grown):
                continue
            out.append(TextBlock(text=text, bbox=tuple(rect), page_number=page_number))
        return out
