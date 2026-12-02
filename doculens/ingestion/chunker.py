"""Knowledge layer, part one: turn a parsed document into indexable chunks.

Text, tables and figures become chunks of the same shape but different
content_type, which is what lets the retrieval layer be queried either as one
unified multimodal index or as three specialised per-modality indexes. That
comparison is the open question the evaluation answers.

Tables and figures are never split: a table row separated from its header is
useless, and a figure's caption plus its internal labels are already compact.
"""

from __future__ import annotations

import re

from ..config import SETTINGS
from ..schema import Chunk, ContentType
from .parser import ParsedDocument

SENT_END = re.compile(r"(?<=[.!?;:])\s+")


def _pack(units: list[str], limit: int, overlap: int) -> list[str]:
    """Greedily pack text units into chunks of at most `limit` characters,
    repeating the tail of each chunk at the head of the next."""
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if size + len(unit) + 1 > limit and current:
            chunks.append(" ".join(current))
            if overlap > 0:
                tail: list[str] = []
                tail_len = 0
                for piece in reversed(current):
                    if tail_len + len(piece) > overlap:
                        break
                    tail.insert(0, piece)
                    tail_len += len(piece) + 1
                current = tail
                size = tail_len
            else:
                current, size = [], 0
        current.append(unit)
        size += len(unit) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


class Chunker:
    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings

    def chunk(self, doc: ParsedDocument) -> list[Chunk]:
        out: list[Chunk] = []
        out += self._text_chunks(doc)
        out += self._table_chunks(doc)
        out += self._figure_chunks(doc)
        return out

    # ------------------------------------------------------------------ text
    def _text_chunks(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in doc.pages:
            units: list[str] = []
            for block in page.blocks:
                units.extend(s for s in SENT_END.split(block.text) if s.strip())
            packed = _pack(units, self.settings.chunk_chars, self.settings.chunk_overlap)
            for i, text in enumerate(packed, start=1):
                chunks.append(
                    Chunk(
                        chunk_id="%s_p%d_c%d" % (doc.document_id, page.page_number, i),
                        document_id=doc.document_id,
                        page_number=page.page_number,
                        content_type=ContentType.TEXT,
                        text=text,
                        source=doc.source,
                        bounding_box=None,
                        extra={"n_blocks": len(page.blocks)},
                    )
                )
        return chunks

    # ----------------------------------------------------------------- table
    def _table_chunks(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for table in doc.tables:
            chunks.append(
                Chunk(
                    chunk_id=table.table_id,
                    document_id=doc.document_id,
                    page_number=table.page_number,
                    content_type=ContentType.TABLE,
                    text=table.flatten(),
                    source=doc.source,
                    bounding_box=table.bounding_box,
                    extra={
                        "table_id": table.table_id,
                        "caption": table.caption,
                        "n_rows": len(table.rows),
                        "n_cols": len(table.header),
                    },
                )
            )
        return chunks

    # ---------------------------------------------------------------- figure
    def _figure_chunks(self, doc: ParsedDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        for fig in doc.figures:
            chunks.append(
                Chunk(
                    chunk_id=fig.figure_id,
                    document_id=doc.document_id,
                    page_number=fig.page_number,
                    content_type=ContentType.FIGURE,
                    text=fig.flatten(),
                    source=doc.source,
                    bounding_box=fig.bounding_box,
                    extra={
                        "figure_id": fig.figure_id,
                        "caption": fig.caption,
                        "kind": fig.kind,
                        "image_path": fig.image_path,
                        "n_labels": len(fig.inner_text),
                    },
                )
            )
        return chunks
