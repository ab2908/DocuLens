"""Minimal PDF authoring helpers built on PyMuPDF.

Used only to generate the sample corpus. Tables are drawn with a full ruling
grid so the PyMuPDF table finder locates them reliably, and charts are drawn as
native vector paths with real text labels, so a figure region carries genuine
axis/legend/data text that the vision path can read back out.
"""

from __future__ import annotations

import fitz  # PyMuPDF

PAGE_W, PAGE_H = 612.0, 792.0
MARGIN = 62.0
BODY_W = PAGE_W - 2 * MARGIN

FONT = "helv"
FONT_B = "hebo"
FONT_I = "heit"

INK = (0.12, 0.12, 0.14)
MUTED = (0.42, 0.42, 0.46)
RULE = (0.72, 0.72, 0.76)
ACCENT = (0.13, 0.36, 0.62)
ACCENT2 = (0.78, 0.36, 0.14)
ACCENT3 = (0.25, 0.55, 0.35)
GRID = (0.85, 0.85, 0.88)


class DocBuilder:
    def __init__(self, title: str, subtitle: str = "") -> None:
        self.doc = fitz.open()
        self.title = title
        self.page: fitz.Page | None = None
        self.y = 0.0
        self.new_page()
        self._title_block(title, subtitle)

    # ---------------------------------------------------------------- pages
    def new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN
        n = self.doc.page_count
        self.page.insert_text(
            (PAGE_W - MARGIN - 40, PAGE_H - 34),
            "page %d" % n,
            fontname=FONT,
            fontsize=8,
            color=MUTED,
        )

    def space(self, h: float) -> None:
        self._ensure(h)
        self.y += h

    def _ensure(self, h: float) -> None:
        if self.y + h > PAGE_H - MARGIN:
            self.new_page()

    # ----------------------------------------------------------------- text
    def _title_block(self, title: str, subtitle: str) -> None:
        self.page.insert_textbox(
            fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + 64),
            title,
            fontname=FONT_B,
            fontsize=17,
            color=INK,
        )
        self.y += 26 if len(title) < 58 else 46
        if subtitle:
            self.page.insert_textbox(
                fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + 40),
                subtitle,
                fontname=FONT,
                fontsize=9.5,
                color=MUTED,
            )
            self.y += 22
        self.page.draw_line(
            fitz.Point(MARGIN, self.y),
            fitz.Point(MARGIN + BODY_W, self.y),
            color=RULE,
            width=0.7,
        )
        self.y += 16

    def heading(self, text: str, size: float = 12.0) -> None:
        self._ensure(40)
        self.space(6)
        self.page.insert_textbox(
            fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + 26),
            text,
            fontname=FONT_B,
            fontsize=size,
            color=INK,
        )
        self.y += size + 9

    def para(self, text: str, size: float = 9.6, leading: float = 1.42, color=INK, font=FONT) -> None:
        rect_h = self._measure(text, size, leading)
        self._ensure(rect_h + 8)
        rect = fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + rect_h + 6)
        self.page.insert_textbox(
            rect, text, fontname=font, fontsize=size, color=color, lineheight=leading
        )
        self.y += rect_h + 9

    def bullets(self, items: list[str], size: float = 9.6) -> None:
        for it in items:
            h = self._measure(it, size, 1.4, width=BODY_W - 18)
            self._ensure(h + 5)
            self.page.insert_text(
                (MARGIN + 3, self.y + size), "-", fontname=FONT_B, fontsize=size, color=ACCENT
            )
            self.page.insert_textbox(
                fitz.Rect(MARGIN + 16, self.y, MARGIN + BODY_W, self.y + h + 5),
                it,
                fontname=FONT,
                fontsize=size,
                color=INK,
                lineheight=1.4,
            )
            self.y += h + 5
        self.y += 4

    def caption(self, text: str) -> None:
        h = self._measure(text, 8.6, 1.35)
        self._ensure(h + 8)
        self.page.insert_textbox(
            fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + h + 6),
            text,
            fontname=FONT_I,
            fontsize=8.6,
            color=MUTED,
            lineheight=1.35,
        )
        self.y += h + 13

    def _measure(self, text: str, size: float, leading: float, width: float | None = None) -> float:
        width = width or BODY_W
        per_line = max(1, int(width / (size * 0.50)))
        lines = 0
        for block in text.split("\n"):
            lines += max(1, -(-len(block) // per_line))
        return lines * size * leading + 2

    # ---------------------------------------------------------------- table
    def _cell(self, rect: fitz.Rect, text: str, font: str, size: float) -> None:
        """Write one table cell.

        insert_textbox silently writes nothing and returns a negative value when
        the rect is shorter than one line, so the return code is checked here -
        a table that looks fine on screen but carries no extractable text would
        otherwise be very easy to ship by accident.
        """
        rc = self.page.insert_textbox(rect, text, fontname=font, fontsize=size, color=INK)
        if rc < 0:
            raise ValueError(
                "cell %r does not fit in %.1f x %.1f pt at %.1fpt"
                % (text, rect.width, rect.height, size)
            )

    def table(
        self,
        header: list[str],
        rows: list[list[str]],
        widths: list[float] | None = None,
        row_h: float = 18.0,
    ) -> fitz.Rect:
        n = len(header)
        widths = widths or [BODY_W / n] * n
        total_h = row_h * (len(rows) + 1)
        self._ensure(total_h + 14)
        x0, y0 = MARGIN, self.y
        self.page.draw_rect(
            fitz.Rect(x0, y0, x0 + sum(widths), y0 + row_h), color=None, fill=(0.94, 0.95, 0.97)
        )
        ys = [y0 + i * row_h for i in range(len(rows) + 2)]
        xs = [x0]
        for w in widths:
            xs.append(xs[-1] + w)
        for yy in ys:
            self.page.draw_line(fitz.Point(xs[0], yy), fitz.Point(xs[-1], yy), color=GRID, width=0.6)
        for xx in xs:
            self.page.draw_line(fitz.Point(xx, ys[0]), fitz.Point(xx, ys[-1]), color=GRID, width=0.6)
        for j, h in enumerate(header):
            self._cell(fitz.Rect(xs[j] + 4, y0 + 2.0, xs[j + 1] - 3, ys[1]), h, FONT_B, 8.4)
        for i, row in enumerate(rows, start=1):
            for j, cell in enumerate(row):
                self._cell(
                    fitz.Rect(xs[j] + 4, ys[i] + 2.0, xs[j + 1] - 3, ys[i + 1]),
                    str(cell),
                    FONT,
                    8.4,
                )
        rect = fitz.Rect(x0, ys[0], xs[-1], ys[len(rows) + 1])
        self.y = ys[len(rows) + 1] + 11
        return rect

    # ---------------------------------------------------------------- charts
    def line_chart(
        self,
        series: dict[str, list[float]],
        xticks: list[str],
        *,
        height: float = 205.0,
        ylabel: str = "",
        xlabel: str = "",
        ymin: float | None = None,
        ymax: float | None = None,
        label_points: bool = True,
    ) -> fitz.Rect:
        self._ensure(height + 22)
        plot = fitz.Rect(MARGIN + 48, self.y + 26, MARGIN + BODY_W - 16, self.y + height - 34)
        allv = [v for vs in series.values() for v in vs]
        span = max(allv) - min(allv) or 1.0
        lo = ymin if ymin is not None else min(allv) - span * 0.22
        hi = ymax if ymax is not None else max(allv) + span * 0.18
        self._axes(plot, lo, hi, xticks, ylabel, xlabel, tick_at_edges=True)
        colors = [ACCENT, ACCENT2, ACCENT3]
        for k, (name, vals) in enumerate(series.items()):
            col = colors[k % len(colors)]
            pts = [self._pt(plot, i, len(vals), v, lo, hi) for i, v in enumerate(vals)]
            for a, b in zip(pts, pts[1:]):
                self.page.draw_line(a, b, color=col, width=1.5)
            for p, v in zip(pts, vals):
                self.page.draw_circle(p, 2.1, color=col, fill=col, width=0.4)
                if label_points:
                    self.page.insert_text(
                        (p.x - 7.5, p.y - 6.5), "%g" % v, fontname=FONT, fontsize=6.2, color=col
                    )
            ly = self.y + 10 + k * 10.5
            lx = plot.x1 - 172
            self.page.draw_line(fitz.Point(lx, ly), fitz.Point(lx + 14, ly), color=col, width=1.7)
            self.page.insert_text((lx + 19, ly + 2.6), name, fontname=FONT, fontsize=7.2, color=INK)
        region = fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + height)
        self.y += height + 5
        return region

    def bar_chart(
        self,
        categories: list[str],
        values: list[float],
        *,
        height: float = 195.0,
        ylabel: str = "",
        xlabel: str = "",
        series_name: str = "",
    ) -> fitz.Rect:
        self._ensure(height + 22)
        plot = fitz.Rect(MARGIN + 48, self.y + 26, MARGIN + BODY_W - 16, self.y + height - 34)
        lo, hi = 0.0, max(values) * 1.24
        self._axes(plot, lo, hi, categories, ylabel, xlabel, tick_at_edges=False)
        n = len(values)
        slot = (plot.x1 - plot.x0) / n
        bw = slot * 0.46
        for i, v in enumerate(values):
            cx = plot.x0 + slot * (i + 0.5)
            top = plot.y1 - (v - lo) / (hi - lo) * (plot.y1 - plot.y0)
            self.page.draw_rect(
                fitz.Rect(cx - bw / 2, top, cx + bw / 2, plot.y1),
                color=ACCENT,
                fill=ACCENT,
                width=0.3,
            )
            self.page.insert_text(
                (cx - 9, top - 4.5), "%g" % v, fontname=FONT_B, fontsize=6.8, color=ACCENT
            )
        if series_name:
            self.page.insert_text(
                (plot.x1 - 150, self.y + 12), series_name, fontname=FONT, fontsize=7.2, color=INK
            )
        region = fitz.Rect(MARGIN, self.y, MARGIN + BODY_W, self.y + height)
        self.y += height + 5
        return region

    # ------------------------------------------------------------- internals
    def _pt(self, plot: fitz.Rect, i: int, n: int, v: float, lo: float, hi: float) -> fitz.Point:
        x = plot.x0 + (plot.x1 - plot.x0) * (i / max(1, n - 1))
        y = plot.y1 - (v - lo) / (hi - lo) * (plot.y1 - plot.y0)
        return fitz.Point(x, y)

    def _axes(
        self,
        plot: fitz.Rect,
        lo: float,
        hi: float,
        xticks: list[str],
        ylabel: str,
        xlabel: str,
        tick_at_edges: bool,
    ) -> None:
        p = self.page
        p.draw_rect(plot, color=None, fill=(0.985, 0.985, 0.99))
        steps = 4
        for s in range(steps + 1):
            v = lo + (hi - lo) * s / steps
            y = plot.y1 - (plot.y1 - plot.y0) * s / steps
            p.draw_line(fitz.Point(plot.x0, y), fitz.Point(plot.x1, y), color=GRID, width=0.5)
            p.insert_text(
                (plot.x0 - 32, y + 2.4), "%.0f" % v, fontname=FONT, fontsize=6.6, color=MUTED
            )
        p.draw_line(fitz.Point(plot.x0, plot.y0), fitz.Point(plot.x0, plot.y1), color=MUTED, width=0.9)
        p.draw_line(fitz.Point(plot.x0, plot.y1), fitz.Point(plot.x1, plot.y1), color=MUTED, width=0.9)
        n = len(xticks)
        for i, t in enumerate(xticks):
            if tick_at_edges:
                x = plot.x0 + (plot.x1 - plot.x0) * (i / max(1, n - 1))
            else:
                slot = (plot.x1 - plot.x0) / n
                x = plot.x0 + slot * (i + 0.5)
            p.insert_text(
                (x - len(t) * 1.75, plot.y1 + 11), t, fontname=FONT, fontsize=6.6, color=MUTED
            )
        if xlabel:
            p.insert_text(
                ((plot.x0 + plot.x1) / 2 - len(xlabel) * 1.9, plot.y1 + 25),
                xlabel,
                fontname=FONT,
                fontsize=7.2,
                color=INK,
            )
        if ylabel:
            p.insert_text(
                (plot.x0 - 42, plot.y0 - 8), ylabel, fontname=FONT, fontsize=7.2, color=INK
            )

    def save(self, path: str) -> None:
        self.doc.set_metadata({"title": self.title, "author": "DocuLens sample corpus"})
        self.doc.save(path, deflate=True, garbage=3)
        self.doc.close()
