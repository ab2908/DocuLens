"""Ingestion orchestration: PDF -> parse -> chunk -> embed -> index -> disk.

The result is a Corpus: the vector store plus the structured table and figure
records. The MCP tool layer is implemented entirely against a Corpus, so every
document capability the agent has goes through this one object.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import SETTINGS
from ..schema import Chunk, FigureRecord, TableRecord, Timer
from ..retrieval.vector_store import VectorStore
from .chunker import Chunker
from .embedder import build_embedder
from .parser import PDFParser


@dataclass
class IngestReport:
    source: str
    document_id: str
    pages: int
    text_chunks: int
    tables: int
    figures: int
    characters: int
    parse_ms: float


@dataclass
class Corpus:
    store: VectorStore
    tables: dict[str, TableRecord] = field(default_factory=dict)
    figures: dict[str, FigureRecord] = field(default_factory=dict)
    documents: dict[str, dict[str, Any]] = field(default_factory=dict)

    # ------------------------------------------------------------- accessors
    def tables_for(self, document_id: str | None = None, page_number: int | None = None) -> list[TableRecord]:
        out = list(self.tables.values())
        if document_id:
            out = [t for t in out if t.document_id == document_id]
        if page_number is not None:
            out = [t for t in out if t.page_number == page_number]
        return sorted(out, key=lambda t: (t.document_id, t.page_number, t.table_id))

    def figures_for(self, document_id: str | None = None, page_number: int | None = None) -> list[FigureRecord]:
        out = list(self.figures.values())
        if document_id:
            out = [f for f in out if f.document_id == document_id]
        if page_number is not None:
            out = [f for f in out if f.page_number == page_number]
        return sorted(out, key=lambda f: (f.document_id, f.page_number, f.figure_id))

    def resolve_document(self, hint: str | None) -> str | None:
        """Accept a document_id, a filename, or a distinctive fragment."""
        if not hint:
            return None
        hint_l = hint.lower()
        if hint in self.documents:
            return hint
        for doc_id, meta in self.documents.items():
            if hint_l in (doc_id, str(meta.get("source", "")).lower()):
                return doc_id
        matches = [d for d in self.documents if hint_l in d]
        return matches[0] if len(matches) == 1 else None

    # ----------------------------------------------------------- persistence
    def save(self, directory: Path | None = None, settings=SETTINGS) -> Path:
        directory = Path(directory or settings.index_dir)
        self.store.save(directory)
        with open(directory / "tables.json", "w", encoding="utf-8") as fh:
            json.dump([t.__dict__ for t in self.tables.values()], fh, ensure_ascii=False, indent=1)
        with open(directory / "figures.json", "w", encoding="utf-8") as fh:
            json.dump([f.__dict__ for f in self.figures.values()], fh, ensure_ascii=False, indent=1)
        with open(directory / "documents.json", "w", encoding="utf-8") as fh:
            json.dump(self.documents, fh, ensure_ascii=False, indent=1)
        return directory

    @classmethod
    def load(cls, directory: Path | None = None, settings=SETTINGS) -> "Corpus":
        directory = Path(directory or settings.index_dir)
        store = VectorStore.load(directory, settings)
        corpus = cls(store=store)
        with open(directory / "tables.json", encoding="utf-8") as fh:
            for d in json.load(fh):
                if d.get("bounding_box"):
                    d["bounding_box"] = tuple(d["bounding_box"])
                rec = TableRecord(**d)
                corpus.tables[rec.table_id] = rec
        with open(directory / "figures.json", encoding="utf-8") as fh:
            for d in json.load(fh):
                d["bounding_box"] = tuple(d["bounding_box"])
                rec = FigureRecord(**d)
                corpus.figures[rec.figure_id] = rec
        with open(directory / "documents.json", encoding="utf-8") as fh:
            corpus.documents = json.load(fh)
        return corpus

    @staticmethod
    def exists(directory: Path | None = None, settings=SETTINGS) -> bool:
        directory = Path(directory or settings.index_dir)
        return VectorStore.exists(directory, settings) and (directory / "documents.json").exists()


class Indexer:
    def __init__(self, settings=SETTINGS) -> None:
        self.settings = settings
        self.parser = PDFParser(settings)
        self.chunker = Chunker(settings)

    def ingest(self, paths: list[str | Path]) -> tuple[Corpus, list[IngestReport], list[Chunk]]:
        reports: list[IngestReport] = []
        all_chunks: list[Chunk] = []
        tables: dict[str, TableRecord] = {}
        figures: dict[str, FigureRecord] = {}
        documents: dict[str, dict[str, Any]] = {}

        for path in paths:
            with Timer() as t:
                parsed = self.parser.parse(path)
            chunks = self.chunker.chunk(parsed)
            all_chunks.extend(chunks)
            for tab in parsed.tables:
                tables[tab.table_id] = tab
            for fig in parsed.figures:
                figures[fig.figure_id] = fig
            documents[parsed.document_id] = {
                "document_id": parsed.document_id,
                "source": parsed.source,
                "path": parsed.path,
                "page_count": parsed.page_count,
                "title": (parsed.metadata.get("title") or parsed.source),
                "file_size_kb": parsed.metadata.get("file_size_kb"),
                "tables": [t.table_id for t in parsed.tables],
                "figures": [f.figure_id for f in parsed.figures],
                "chunks": len(chunks),
            }
            stats = parsed.stats()
            reports.append(
                IngestReport(
                    source=parsed.source,
                    document_id=parsed.document_id,
                    pages=stats["pages"],
                    text_chunks=sum(1 for c in chunks if c.content_type.value == "text"),
                    tables=stats["tables"],
                    figures=stats["figures"],
                    characters=stats["characters"],
                    parse_ms=t.ms,
                )
            )

        store = VectorStore(build_embedder(self.settings), self.settings).build(all_chunks)
        corpus = Corpus(store=store, tables=tables, figures=figures, documents=documents)
        return corpus, reports, all_chunks
