"""Text RAG: plain semantic retrieval over prose chunks.

The baseline arm of the experiment. `retrieve_unified` searches one index
containing every modality; `retrieve` searches only the text index. The
difference between those two calls is the whole question the evaluation asks.
"""

from __future__ import annotations

from ..config import SETTINGS
from ..schema import ContentType, Evidence
from .vector_store import Hit, VectorStore


def _to_evidence(hit: Hit, origin: str) -> Evidence:
    return Evidence(
        content=hit.chunk.text,
        document_id=hit.chunk.document_id,
        source=hit.chunk.source,
        page_number=hit.chunk.page_number,
        content_type=hit.chunk.content_type,
        score=hit.score,
        origin=origin,
        chunk_id=hit.chunk.chunk_id,
        detail={"dense": round(hit.dense, 4), "lexical": round(hit.lexical, 4), "rank": hit.rank},
    )


class TextRAG:
    def __init__(self, store: VectorStore, settings=SETTINGS) -> None:
        self.store = store
        self.settings = settings

    def retrieve(
        self, query: str, k: int | None = None, document_id: str | None = None
    ) -> list[Evidence]:
        hits = self.store.search(
            query, k=k or self.settings.top_k, content_type=ContentType.TEXT, document_id=document_id
        )
        return [_to_evidence(h, "text_rag") for h in hits]

    def retrieve_unified(
        self, query: str, k: int | None = None, document_id: str | None = None
    ) -> list[Evidence]:
        """Single multimodal index: text, tables and figures ranked together."""
        hits = self.store.search(
            query, k=k or self.settings.top_k, content_type=None, document_id=document_id
        )
        return [_to_evidence(h, "unified_rag") for h in hits]
