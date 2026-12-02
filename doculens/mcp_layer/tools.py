"""MCP tool layer: document capabilities as explicitly declared tools.

The five tools named in the architecture document, each with a JSON Schema and
one implementation:

  pdf_search()        semantic search, optionally filtered by modality/document
  pdf_get_page()      everything on one page: text, tables, figures
  table_extract()     structured table content plus a derived reading
  image_analyze()     figure analysis, via VLM when available
  document_metadata() document inventory

Why route the agent's capabilities through a tool interface at all, when it
could call the Python objects directly: the tool boundary is where arguments
get validated, calls get logged with their latency, and the same declarations
can be served over stdio to any MCP client without the agent changing. The
registry here is the in-process transport; `server.py` exposes the identical
declarations over the wire.

Schemas are hand-written rather than generated because they are a contract - the
descriptions are what a model reads to decide which tool to call, so they are
part of the prompt, not documentation.
"""

from __future__ import annotations

from typing import Any

from ..config import SETTINGS
from ..retrieval.table_agent import TableAgent
from ..retrieval.text_rag import TextRAG
from ..retrieval.vision_agent import VisionAgent
from ..schema import ContentType

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "pdf_search",
        "description": (
            "Search the indexed documents for passages relevant to a query. "
            "Set content_type to 'table' or 'figure' to restrict the search to "
            "one modality, or leave it unset to search text, tables and figures "
            "together. Returns ranked passages with their document and page."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "k": {
                    "type": "integer",
                    "description": "Number of passages to return (1-20).",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
                "content_type": {
                    "type": "string",
                    "enum": ["text", "table", "figure"],
                    "description": "Restrict results to one modality.",
                },
                "document_id": {
                    "type": "string",
                    "description": "Restrict the search to a single document.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "pdf_get_page",
        "description": (
            "Retrieve the full content of one page: its text, any tables on it, "
            "and any figures on it. Use this to check the surrounding context of "
            "a passage, or to verify a citation before relying on it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string", "description": "Document identifier."},
                "page_number": {
                    "type": "integer",
                    "description": "1-based page number.",
                    "minimum": 1,
                },
            },
            "required": ["document_id", "page_number"],
            "additionalProperties": False,
        },
    },
    {
        "name": "table_extract",
        "description": (
            "Extract tables as structured rows and read them against a question. "
            "Resolves the relevant column and rows and computes a comparison "
            "when the question implies one (lowest, highest, average, total, "
            "difference). Use this for any question whose answer is a value in a "
            "table, or a comparison between values in a table."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The question the table should be read against.",
                },
                "document_id": {"type": "string", "description": "Restrict to one document."},
                "page_number": {
                    "type": "integer",
                    "description": "Restrict to tables on one page.",
                    "minimum": 1,
                },
                "table_id": {"type": "string", "description": "Return one specific table."},
                "k": {
                    "type": "integer",
                    "description": "Maximum number of tables to return.",
                    "minimum": 1,
                    "maximum": 5,
                    "default": 2,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "image_analyze",
        "description": (
            "Analyse a figure, chart, plot or diagram. Recovers the axes, the "
            "categories and the plotted values from the figure, and reports the "
            "peak, the minimum and the trend. Use this for any question that "
            "refers to a figure, a chart, a trend, or something 'shown in' the "
            "document rather than stated in its text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The question to answer about the figure.",
                },
                "document_id": {"type": "string", "description": "Restrict to one document."},
                "page_number": {
                    "type": "integer",
                    "description": "Restrict to figures on one page.",
                    "minimum": 1,
                },
                "figure_id": {"type": "string", "description": "Analyse one specific figure."},
                "k": {
                    "type": "integer",
                    "description": "Maximum number of figures to analyse.",
                    "minimum": 1,
                    "maximum": 5,
                    "default": 1,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "document_metadata",
        "description": (
            "List the indexed documents with their page counts and how many "
            "tables and figures each contains. Use this to find out what is "
            "available before searching, or to resolve a document name."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "document_id": {
                    "type": "string",
                    "description": "Return metadata for one document only.",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    },
]


class DocumentTools:
    """The implementations behind the five MCP tools."""

    def __init__(self, corpus, llm=None, settings=SETTINGS) -> None:
        self.corpus = corpus
        self.settings = settings
        self.text_rag = TextRAG(corpus.store, settings)
        self.table_agent = TableAgent(corpus, settings)
        self.vision_agent = VisionAgent(corpus, llm, settings)

    # ------------------------------------------------------------ pdf_search
    def pdf_search(
        self,
        query: str,
        k: int = 5,
        content_type: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        doc = self.corpus.resolve_document(document_id)
        ct = ContentType(content_type) if content_type else None
        hits = self.corpus.store.search(query, k=k, content_type=ct, document_id=doc)
        return {
            "query": query,
            "content_type": content_type or "all",
            "results": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "document_id": h.chunk.document_id,
                    "source": h.chunk.source,
                    "page_number": h.chunk.page_number,
                    "content_type": h.chunk.content_type.value,
                    "score": round(h.score, 4),
                    "dense": round(h.dense, 4),
                    "lexical": round(h.lexical, 4),
                    "text": h.chunk.text,
                }
                for h in hits
            ],
        }

    # ---------------------------------------------------------- pdf_get_page
    def pdf_get_page(self, document_id: str, page_number: int) -> dict[str, Any]:
        doc = self.corpus.resolve_document(document_id)
        if doc is None:
            return {"error": "unknown document_id %r" % document_id,
                    "available": list(self.corpus.documents)}
        meta = self.corpus.documents[doc]
        if not 1 <= page_number <= int(meta["page_count"]):
            return {
                "error": "page %d out of range for %s (1-%s)"
                % (page_number, doc, meta["page_count"])
            }
        chunks = self.corpus.store.page_chunks(doc, page_number)
        return {
            "document_id": doc,
            "source": meta["source"],
            "page_number": page_number,
            "text": "\n".join(
                c.text for c in chunks if c.content_type is ContentType.TEXT
            ),
            "tables": [
                {
                    "table_id": t.table_id,
                    "caption": t.caption,
                    "header": t.header,
                    "rows": t.rows,
                }
                for t in self.corpus.tables_for(doc, page_number)
            ],
            "figures": [
                {
                    "figure_id": f.figure_id,
                    "caption": f.caption,
                    "kind": f.kind,
                    "labels": f.inner_text,
                }
                for f in self.corpus.figures_for(doc, page_number)
            ],
        }

    # --------------------------------------------------------- table_extract
    def table_extract(
        self,
        query: str,
        document_id: str | None = None,
        page_number: int | None = None,
        table_id: str | None = None,
        k: int = 2,
    ) -> dict[str, Any]:
        doc = self.corpus.resolve_document(document_id)
        if table_id:
            table = self.corpus.tables.get(table_id)
            if table is None:
                return {"error": "unknown table_id %r" % table_id}
            candidates = [table]
        elif page_number is not None:
            candidates = self.corpus.tables_for(doc, page_number)
        else:
            evidence = self.table_agent.analyse(query, k=k, document_id=doc)
            return {
                "query": query,
                "tables": [
                    {
                        "table_id": e.chunk_id,
                        "document_id": e.document_id,
                        "source": e.source,
                        "page_number": e.page_number,
                        "score": round(e.score, 4),
                        "caption": e.detail.get("caption", ""),
                        "column": e.detail.get("column"),
                        "aggregation": e.detail.get("aggregation"),
                        "rows_matched": e.detail.get("rows_matched"),
                        "derived": e.detail.get("derived"),
                        "rendered": e.content,
                    }
                    for e in evidence
                ],
            }

        return {
            "query": query,
            "tables": [
                {
                    "table_id": t.table_id,
                    "document_id": t.document_id,
                    "source": t.source,
                    "page_number": t.page_number,
                    "caption": t.caption,
                    "header": t.header,
                    "rows": t.rows,
                    **self.table_agent.read(query, t),
                }
                for t in candidates[:k]
            ],
        }

    # --------------------------------------------------------- image_analyze
    def image_analyze(
        self,
        query: str,
        document_id: str | None = None,
        page_number: int | None = None,
        figure_id: str | None = None,
        k: int = 1,
    ) -> dict[str, Any]:
        doc = self.corpus.resolve_document(document_id)
        if figure_id:
            fig = self.corpus.figures.get(figure_id)
            if fig is None:
                return {"error": "unknown figure_id %r" % figure_id}
            figures = [fig]
        elif page_number is not None:
            figures = self.corpus.figures_for(doc, page_number)
        else:
            evidence = self.vision_agent.analyse(query, k=k, document_id=doc)
            return {
                "query": query,
                "figures": [
                    {
                        "figure_id": e.chunk_id,
                        "document_id": e.document_id,
                        "source": e.source,
                        "page_number": e.page_number,
                        "score": round(e.score, 4),
                        "rendered": e.content,
                        **e.detail,
                    }
                    for e in evidence
                ],
            }

        return {
            "query": query,
            "figures": [
                {
                    "figure_id": f.figure_id,
                    "document_id": f.document_id,
                    "source": f.source,
                    "page_number": f.page_number,
                    **self.vision_agent.read(query, f),
                }
                for f in figures[:k]
            ],
        }

    # ----------------------------------------------------- document_metadata
    def document_metadata(self, document_id: str | None = None) -> dict[str, Any]:
        doc = self.corpus.resolve_document(document_id) if document_id else None
        items = [doc] if doc else list(self.corpus.documents)
        counts = self.corpus.store.counts()
        return {
            "index": {
                "chunks_total": counts["total"],
                "chunks_text": counts.get("text", 0),
                "chunks_table": counts.get("table", 0),
                "chunks_figure": counts.get("figure", 0),
                "embedding_backend": self.corpus.store.embedder.name,
                "embedding_dim": self.corpus.store.embedder.dim,
            },
            "documents": [
                {
                    "document_id": d,
                    "source": self.corpus.documents[d]["source"],
                    "title": self.corpus.documents[d].get("title"),
                    "page_count": self.corpus.documents[d]["page_count"],
                    "tables": len(self.corpus.documents[d].get("tables", [])),
                    "figures": len(self.corpus.documents[d].get("figures", [])),
                    "chunks": self.corpus.documents[d].get("chunks"),
                    "file_size_kb": self.corpus.documents[d].get("file_size_kb"),
                }
                for d in items
            ],
        }
