"""Knowledge layer, part three: the vector database.

FAISS inner-product indexes over L2-normalised vectors, so the inner product is
cosine similarity. The store keeps four indexes:

  unified   every chunk, regardless of modality. This is the "one shared
            multimodal retrieval pipeline" arm of the experiment.
  text / table / figure
            one index per modality. This is the "separate retrievers behind an
            agentic router" arm.

Both arms are built from exactly the same vectors, so the evaluation compares
retrieval strategies rather than embedding quality.

Scoring is hybrid where the embedder exposes a lexical view: a blend of the
dense cosine and a sparse TF-IDF cosine. On technical documents the sparse half
is what makes queries containing "IP54" or "epoch 80" land on the right page.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from ..config import SETTINGS
from ..ingestion.embedder import BaseEmbedder, load_embedder
from ..schema import Chunk, ContentType

DENSE_WEIGHT = 0.55
LEXICAL_WEIGHT = 0.45


@dataclass
class Hit:
    chunk: Chunk
    score: float
    dense: float
    lexical: float
    rank: int


class VectorStore:
    def __init__(self, embedder: BaseEmbedder, settings=SETTINGS) -> None:
        self.embedder = embedder
        self.settings = settings
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self._indexes: dict[str, faiss.Index] = {}
        self._rows: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ build
    def build(self, chunks: list[Chunk]) -> "VectorStore":
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        self.vectors = self.embedder.encode(texts)

        self._indexes.clear()
        self._rows.clear()
        self._add_index("unified", list(range(len(chunks))))
        for ct in ContentType:
            rows = [i for i, c in enumerate(chunks) if c.content_type is ct]
            if rows:
                self._add_index(ct.value, rows)
        return self

    def _add_index(self, name: str, rows: list[int]) -> None:
        index = faiss.IndexFlatIP(self.vectors.shape[1])
        index.add(np.ascontiguousarray(self.vectors[rows]))
        self._indexes[name] = index
        self._rows[name] = rows

    # ----------------------------------------------------------------- search
    def search(
        self,
        query: str,
        k: int = 5,
        content_type: ContentType | str | None = None,
        document_id: str | None = None,
        hybrid: bool = True,
    ) -> list[Hit]:
        if self.vectors is None:
            raise RuntimeError("store is empty; run build() or load() first")

        name = "unified"
        if content_type is not None:
            name = content_type.value if isinstance(content_type, ContentType) else str(content_type)
            if name not in self._indexes:
                return []

        rows = self._rows[name]
        index = self._indexes[name]
        qv = self.embedder.encode([query])
        # over-fetch so that the lexical blend and the document filter still have
        # candidates left to work with
        probe = min(len(rows), max(k * 6, 24))
        dense_scores, dense_ids = index.search(np.ascontiguousarray(qv), probe)

        lexical_all = self.embedder.lexical_scores(query) if hybrid else None

        scored: list[tuple[float, float, float, int]] = []
        for local_id, dense in zip(dense_ids[0], dense_scores[0]):
            if local_id < 0:
                continue
            global_id = rows[int(local_id)]
            chunk = self.chunks[global_id]
            if document_id and chunk.document_id != document_id:
                continue
            lex = float(lexical_all[global_id]) if lexical_all is not None else 0.0
            if lexical_all is not None:
                blended = DENSE_WEIGHT * float(dense) + LEXICAL_WEIGHT * lex
            else:
                blended = float(dense)
            scored.append((blended, float(dense), lex, global_id))

        # A purely dense shortlist can miss a chunk whose only merit is an exact
        # token match, so fold in the top lexical candidates before ranking.
        if lexical_all is not None:
            allowed = set(rows)
            for global_id in np.argsort(-lexical_all)[: k * 3]:
                gid = int(global_id)
                if gid not in allowed or any(s[3] == gid for s in scored):
                    continue
                chunk = self.chunks[gid]
                if document_id and chunk.document_id != document_id:
                    continue
                dense = float(self.vectors[gid] @ qv[0])
                lex = float(lexical_all[gid])
                scored.append((DENSE_WEIGHT * dense + LEXICAL_WEIGHT * lex, dense, lex, gid))

        scored.sort(key=lambda s: -s[0])
        return [
            Hit(chunk=self.chunks[gid], score=blended, dense=dense, lexical=lex, rank=i)
            for i, (blended, dense, lex, gid) in enumerate(scored[:k], start=1)
        ]

    # ------------------------------------------------------------- accessors
    def by_id(self, chunk_id: str) -> Chunk | None:
        for c in self.chunks:
            if c.chunk_id == chunk_id:
                return c
        return None

    def page_chunks(self, document_id: str, page_number: int) -> list[Chunk]:
        return [
            c
            for c in self.chunks
            if c.document_id == document_id and c.page_number == page_number
        ]

    def documents(self) -> list[str]:
        seen: list[str] = []
        for c in self.chunks:
            if c.document_id not in seen:
                seen.append(c.document_id)
        return seen

    def counts(self) -> dict[str, int]:
        out = {"total": len(self.chunks)}
        for ct in ContentType:
            out[ct.value] = sum(1 for c in self.chunks if c.content_type is ct)
        return out

    # ----------------------------------------------------------- persistence
    def save(self, directory: Path | None = None) -> Path:
        directory = Path(directory or self.settings.index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        for name, index in self._indexes.items():
            faiss.write_index(index, str(directory / ("%s.faiss" % name)))
        np.save(directory / "vectors.npy", self.vectors)
        with open(directory / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for c in self.chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        with open(directory / "rows.json", "w", encoding="utf-8") as fh:
            json.dump(self._rows, fh)
        self.embedder.save(directory / "embedder.pkl")
        return directory

    @classmethod
    def load(cls, directory: Path | None = None, settings=SETTINGS) -> "VectorStore":
        directory = Path(directory or settings.index_dir)
        embedder = load_embedder(directory / "embedder.pkl", settings)
        store = cls(embedder, settings)
        store.vectors = np.load(directory / "vectors.npy")
        with open(directory / "chunks.jsonl", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                d["content_type"] = ContentType(d["content_type"])
                if d.get("bounding_box"):
                    d["bounding_box"] = tuple(d["bounding_box"])
                store.chunks.append(Chunk(**d))
        with open(directory / "rows.json", encoding="utf-8") as fh:
            store._rows = {k: list(v) for k, v in json.load(fh).items()}
        for name in store._rows:
            path = directory / ("%s.faiss" % name)
            if path.exists():
                store._indexes[name] = faiss.read_index(str(path))
        return store

    @staticmethod
    def exists(directory: Path | None = None, settings=SETTINGS) -> bool:
        directory = Path(directory or settings.index_dir)
        return (directory / "chunks.jsonl").exists() and (directory / "embedder.pkl").exists()
