"""The backend's service layer: everything the HTTP routes do, without HTTP.

Holds the loaded indexes and agents, keyed by collection, index version and
generation backend, so a question does not reload the embedding model. Each
agent has a lock because its tool registry keeps a per-question call log; two
questions on the same agent at once would interleave their logs. Indexing a
collection takes that collection's lock and drops its cached agents.

Answers leave this layer as plain JSON-ready dicts, with the page region each
piece of evidence came from already resolved, so the frontend needs nothing
but HTTP.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .. import webapp
from ..config import SETTINGS
from ..schema import Answer, ContentType, GuardReport, GuardVerdict

BACKENDS = {
    "extractive": "Offline extractive (no model)",
    "ollama": "Local model (Ollama, %s)" % SETTINGS.ollama_model,
}
PIPELINES = ("agentic", "unified")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class ServiceError(Exception):
    """A request the service cannot honour; `status` is the HTTP code to use."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class DocuLensService:
    def __init__(self) -> None:
        self._corpora: dict[tuple[str, float], Any] = {}
        self._agents: dict[tuple[str, float, str], tuple[Any, threading.Lock]] = {}
        self._build = threading.Lock()  # guards the two caches above
        self._collection_locks = {c: threading.Lock() for c in webapp.COLLECTIONS}
        self._jobs: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------ collections
    @staticmethod
    def _check_collection(name: str) -> None:
        if name not in webapp.COLLECTIONS:
            raise ServiceError(
                "unknown collection %r; available: %s" % (name, ", ".join(webapp.COLLECTIONS)), 404
            )

    def corpus(self, collection: str):
        """The loaded index for a collection, or None if it has not been built."""
        from ..ingestion.indexer import Corpus

        self._check_collection(collection)
        settings = webapp.collection_settings(collection)
        key = (collection, webapp.index_signature(settings))
        with self._build:
            if key not in self._corpora:
                if not Corpus.exists(settings=settings):
                    return None
                # an older version of this collection's index is no longer needed
                for old in [k for k in self._corpora if k[0] == collection]:
                    del self._corpora[old]
                self._corpora[key] = Corpus.load(settings=settings)
            return self._corpora[key]

    def _require_corpus(self, collection: str):
        corpus = self.corpus(collection)
        if corpus is None:
            raise ServiceError("collection %r has not been indexed yet" % collection, 409)
        return corpus

    def agent(self, collection: str, llm: str) -> tuple[Any, threading.Lock]:
        from ..agent.orchestrator import DocuLensAgent
        from ..generation.llm import build_backend

        if llm not in BACKENDS:
            raise ServiceError("unknown llm %r; available: %s" % (llm, ", ".join(BACKENDS)))
        corpus = self._require_corpus(collection)
        settings = webapp.collection_settings(collection)
        key = (collection, webapp.index_signature(settings), llm)
        with self._build:
            if key not in self._agents:
                for old in [k for k in self._agents if k[0] == collection and k[1] != key[1]]:
                    del self._agents[old]
                backend = build_backend(replace(settings, llm_backend=llm))
                self._agents[key] = (DocuLensAgent(corpus, backend, settings), threading.Lock())
            return self._agents[key]

    def collections(self) -> list[dict[str, Any]]:
        out = []
        for name, label in webapp.COLLECTIONS.items():
            settings = webapp.collection_settings(name)
            pdfs = sorted(Path(settings.documents_dir).glob("*.pdf"))
            corpus = self.corpus(name)
            out.append(
                {
                    "name": name,
                    "label": label,
                    "writable": name == "uploads",
                    "files": [p.name for p in pdfs],
                    "indexed": corpus is not None,
                    "documents": len(corpus.documents) if corpus else 0,
                    # changes whenever the collection is re-indexed; clients key caches on it
                    "index_version": webapp.index_signature(settings),
                }
            )
        return out

    def documents(self, collection: str) -> list[dict[str, Any]]:
        corpus = self._require_corpus(collection)
        return [self._doc_summary(d) for _, d in sorted(corpus.documents.items())]

    @staticmethod
    def _doc_summary(meta: dict[str, Any]) -> dict[str, Any]:
        return {
            "document_id": meta["document_id"],
            "source": meta["source"],
            "title": meta.get("title") or meta["source"],
            "pages": meta["page_count"],
            "chunks": meta["chunks"],
            "tables": len(meta["tables"]),
            "figures": len(meta["figures"]),
        }

    def document(self, collection: str, document_id: str) -> dict[str, Any]:
        corpus = self._require_corpus(collection)
        if document_id not in corpus.documents:
            raise ServiceError("no document %r in %s" % (document_id, collection), 404)
        out = self._doc_summary(corpus.documents[document_id])
        out["table_records"] = [self._table(t) for t in corpus.tables_for(document_id)]
        out["figure_records"] = [self._figure(collection, f) for f in corpus.figures_for(document_id)]
        return out

    @staticmethod
    def _table(t) -> dict[str, Any]:
        return {
            "table_id": t.table_id,
            "page_number": t.page_number,
            "caption": t.caption,
            "header": t.header,
            "rows": t.rows,
            "bounding_box": list(t.bounding_box) if t.bounding_box else None,
        }

    @staticmethod
    def _figure(collection: str, f) -> dict[str, Any]:
        return {
            "figure_id": f.figure_id,
            "page_number": f.page_number,
            "caption": f.caption,
            "kind": f.kind,
            "elements": f.elements,
            "bounding_box": list(f.bounding_box),
            "image_url": "/collections/%s/figures/%s.png" % (collection, f.figure_id)
            if f.image_path and Path(f.image_path).is_file()
            else None,
        }

    # -------------------------------------------------------------- indexing
    def reindex(self, collection: str) -> dict[str, Any]:
        self._check_collection(collection)
        settings = webapp.collection_settings(collection)
        with self._collection_locks[collection]:
            reports = webapp.build_index(settings)
            with self._build:
                for k in [k for k in self._corpora if k[0] == collection]:
                    del self._corpora[k]
                for k in [k for k in self._agents if k[0] == collection]:
                    del self._agents[k]
        return {
            "collection": collection,
            "documents": [asdict(r) for r in reports],
            "empty": [r.source for r in reports if r.text_chunks == 0 and r.tables == 0 and r.figures == 0],
        }

    def upload(self, collection: str, files: list[tuple[str, bytes]]) -> dict[str, Any]:
        self._check_collection(collection)
        if collection != "uploads":
            raise ServiceError("only the uploads collection accepts files", 403)
        settings = webapp.collection_settings(collection)
        saved, skipped = [], []
        for name, data in files:
            if len(data) > MAX_UPLOAD_BYTES:
                skipped.append({"file": name, "reason": "larger than %d MB" % (MAX_UPLOAD_BYTES // 2**20)})
                continue
            reason = webapp.check_pdf(data)
            if reason:
                skipped.append({"file": name, "reason": reason})
                continue
            saved.append(webapp.save_upload(settings, name, data).name)
        result = self.reindex(collection) if saved else {"collection": collection, "documents": [], "empty": []}
        result.update({"saved": saved, "skipped": skipped})
        return result

    def delete(self, collection: str, filename: str) -> dict[str, Any]:
        self._check_collection(collection)
        if collection != "uploads":
            raise ServiceError("only the uploads collection can be modified", 403)
        # the name must be one we could have written, so it cannot escape the folder
        if webapp.safe_filename(filename) != filename:
            raise ServiceError("invalid file name %r" % filename)
        settings = webapp.collection_settings(collection)
        if not (Path(settings.documents_dir) / filename).is_file():
            raise ServiceError("no file %r in %s" % (filename, collection), 404)
        webapp.remove_document(settings, filename)
        return self.reindex(collection)

    # --------------------------------------------------------------- answers
    def ask(
        self,
        collection: str,
        question: str,
        pipeline: str = "agentic",
        llm: str = "extractive",
        document_id: str | None = None,
    ) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ServiceError("question is empty")
        if pipeline not in (*PIPELINES, "compare"):
            raise ServiceError("pipeline must be agentic, unified or compare")
        agent, lock = self.agent(collection, llm)
        if document_id and document_id not in agent.corpus.documents:
            raise ServiceError("no document %r in %s" % (document_id, collection), 404)
        answers: dict[str, Any] = {}
        with lock:
            if pipeline in ("agentic", "compare"):
                answers["agentic"] = agent.answer(question, document_id=document_id)
            if pipeline in ("unified", "compare"):
                answers["unified"] = agent.answer_unified(question, document_id=document_id)
        fallback = getattr(agent.llm, "fallback_from", None)
        return {
            "question": question,
            "collection": collection,
            "llm": llm,
            "llm_used": agent.llm.name,
            "llm_warning": ("%s is unavailable (%s); used the offline extractive backend" % fallback)
            if fallback
            else None,
            "answers": {k: self._answer(collection, agent.corpus, a) for k, a in answers.items()},
        }

    def _answer(self, collection: str, corpus, a: Answer) -> dict[str, Any]:
        status, label = _status(a)
        return {
            "text": a.text,
            "status": status,
            "status_label": label,
            "refused": a.refused,
            "backend": a.backend,
            "latency_ms": round(a.latency_ms, 1),
            "cited_pages": [[s, p] for s, p in a.cited_pages],
            "route": None
            if a.route is None
            else {
                "route": a.route.route.value,
                "decided_by": a.route.decided_by,
                "rationale": a.route.rationale,
                "scores": a.route.scores,
                "explicit_refs": a.route.explicit_refs,
                "tools": a.route.tools,
            },
            "input_guard": _guard(a.input_guard),
            "output_guard": _guard(a.output_guard),
            "tool_calls": a.tool_calls,
            "trace": [
                {"stage": s.name, "layer": s.layer, "detail": s.detail, "duration_ms": round(s.duration_ms, 2)}
                for s in a.trace
            ],
            "evidence": [self._evidence(collection, corpus, e) for e in a.evidence],
        }

    def _evidence(self, collection: str, corpus, e) -> dict[str, Any]:
        out: dict[str, Any] = {
            "content": e.content,
            "document_id": e.document_id,
            "source": e.source,
            "page_number": e.page_number,
            "content_type": e.content_type.value,
            "score": round(float(e.score), 4),
            "origin": e.origin,
            "chunk_id": e.chunk_id,
            "detail": _jsonable(e.detail),
            "highlight": [list(r) for r in self._evidence_rects(corpus, e)],
            "table": None,
            "figure": None,
        }
        if e.content_type is ContentType.TABLE and e.chunk_id in corpus.tables:
            out["table"] = self._table(corpus.tables[e.chunk_id])
        if e.content_type is ContentType.FIGURE and e.chunk_id in corpus.figures:
            out["figure"] = self._figure(collection, corpus.figures[e.chunk_id])
        return out

    @staticmethod
    def _evidence_rects(corpus, e) -> list[tuple[float, ...]]:
        """Where on its page an evidence item sits, as rectangles to highlight."""
        if e.content_type is ContentType.TABLE and e.chunk_id in corpus.tables:
            bb = corpus.tables[e.chunk_id].bounding_box
            return [tuple(bb)] if bb else []
        if e.content_type is ContentType.FIGURE and e.chunk_id in corpus.figures:
            return [tuple(corpus.figures[e.chunk_id].bounding_box)]
        chunk = corpus.store.by_id(e.chunk_id) if e.chunk_id else None
        if chunk is not None and chunk.bounding_box:
            return [tuple(chunk.bounding_box)]
        path = _doc_path(corpus, e.document_id)
        return [tuple(r) for r in webapp.locate_text(path, e.page_number, e.content)] if path else []

    # ---------------------------------------------------------------- images
    def page_png(
        self,
        collection: str,
        document_id: str,
        page: int,
        rects: list[tuple[float, float, float, float]] | None = None,
        outline_detected: bool = False,
        dpi: int = 110,
    ) -> bytes:
        corpus = self._require_corpus(collection)
        path = _doc_path(corpus, document_id)
        if path is None:
            raise ServiceError("no document %r in %s" % (document_id, collection), 404)
        pages = corpus.documents[document_id]["page_count"]
        if not 1 <= page <= pages:
            raise ServiceError("page must be between 1 and %d" % pages, 404)
        if not 50 <= dpi <= 200:
            raise ServiceError("dpi must be between 50 and 200")
        boxes = list(rects or [])
        if outline_detected:
            boxes += [
                tuple(r.bounding_box)
                for r in corpus.tables_for(document_id, page) + corpus.figures_for(document_id, page)
                if r.bounding_box
            ]
        return webapp.render_page(path, page, tuple(boxes), dpi=dpi)

    def figure_png(self, collection: str, figure_id: str) -> bytes:
        corpus = self._require_corpus(collection)
        fig = corpus.figures.get(figure_id)
        if fig is None or not fig.image_path or not Path(fig.image_path).is_file():
            raise ServiceError("no figure image %r in %s" % (figure_id, collection), 404)
        return Path(fig.image_path).read_bytes()

    # ------------------------------------------------------------ benchmarks
    def question_sets(self) -> list[dict[str, Any]]:
        from ..evaluation.benchmark import load_benchmark

        out = []
        for name, (collection, path, description) in webapp.QUESTION_SETS.items():
            if not path.exists():
                continue
            results = []
            for llm in BACKENDS:
                for mode in ("additive", "replace"):
                    f = SETTINGS.root / "benchmark" / webapp.results_filename(llm, name, mode)
                    if f.exists():
                        results.append({"llm": llm, "specialists": mode})
            out.append(
                {
                    "name": name,
                    "collection": collection,
                    "description": description,
                    "questions": len(load_benchmark(path)["items"]),
                    "results": results,
                }
            )
        return out

    def results(self, name: str, llm: str = "ollama", specialists: str = "additive") -> dict[str, Any]:
        if name not in webapp.QUESTION_SETS:
            raise ServiceError("unknown question set %r" % name, 404)
        if specialists not in ("additive", "replace"):
            raise ServiceError("specialists must be additive or replace")
        f = SETTINGS.root / "benchmark" / webapp.results_filename(llm, name, specialists)
        if not f.exists():
            raise ServiceError("no saved %s/%s results for %s" % (llm, specialists, name), 404)
        return json.loads(f.read_text(encoding="utf-8"))

    def start_benchmark(self, name: str, llm: str) -> dict[str, Any]:
        """Run a question set in the background with the current settings.
        Results are kept in memory with the job; saved results are untouched."""
        if name not in webapp.QUESTION_SETS:
            raise ServiceError("unknown question set %r" % name, 404)
        collection, path, _ = webapp.QUESTION_SETS[name]
        agent, lock = self.agent(collection, llm)
        job_id = uuid.uuid4().hex[:12]
        job = {"id": job_id, "set": name, "llm": llm, "status": "running", "started": time.time(),
               "finished": None, "error": None, "result": None}
        self._jobs[job_id] = job

        def work() -> None:
            from ..evaluation.benchmark import BenchmarkRunner, load_benchmark, results_payload

            try:
                with lock:
                    summaries = BenchmarkRunner(agent, agent.settings).run_both(load_benchmark(path)["items"])
                job["result"] = results_payload(summaries)
                job["status"] = "done"
            except Exception as exc:  # noqa: BLE001 - reported through the job
                job["status"], job["error"] = "failed", repr(exc)
            job["finished"] = time.time()

        threading.Thread(target=work, daemon=True, name="benchmark-" + job_id).start()
        return {k: v for k, v in job.items() if k != "result"}

    def job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self._jobs:
            raise ServiceError("no job %r" % job_id, 404)
        return self._jobs[job_id]

    # ----------------------------------------------------------------- tools
    def tools(self, collection: str) -> list[dict[str, Any]]:
        agent, _ = self.agent(collection, "extractive")
        return agent.registry.list_tools()

    def call_tool(self, collection: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        from ..mcp_layer.registry import ToolError

        agent, lock = self.agent(collection, "extractive")
        try:
            with lock:
                return _jsonable(agent.registry.call(name, arguments))
        except ToolError as exc:
            raise ServiceError(str(exc)) from exc

    # ---------------------------------------------------------------- health
    def health(self) -> dict[str, Any]:
        ollama: dict[str, Any] = {"model": SETTINGS.ollama_model, "reachable": False, "model_installed": False}
        try:
            import ollama as ollama_client

            models = {m.model for m in ollama_client.list().models}
            wanted = SETTINGS.ollama_model if ":" in SETTINGS.ollama_model else SETTINGS.ollama_model + ":latest"
            ollama.update({"reachable": True, "model_installed": wanted in models})
        except Exception as exc:  # noqa: BLE001 - health reports, it does not fail
            ollama["error"] = str(exc)[:200]
        return {
            "status": "ok",
            "backends": BACKENDS,
            "default_llm": SETTINGS.llm_backend,
            "specialists": SETTINGS.specialist_mode,
            "embeddings": SETTINGS.embedding_backend,
            "ollama": ollama,
        }


# --------------------------------------------------------------------------- #
def _status(a: Answer) -> tuple[str, str]:
    if a.input_guard and a.input_guard.verdict is GuardVerdict.BLOCK:
        return "blocked", "Blocked by the input guardrail"
    if a.output_guard and a.output_guard.verdict is GuardVerdict.BLOCK:
        return "withheld", "Withheld by the output guardrail"
    if a.refused:
        return "declined", "Declined: not enough evidence"
    return "answered", "Answered"


def _guard(report: GuardReport | None) -> dict[str, Any] | None:
    if report is None:
        return None
    return {
        "verdict": report.verdict.value,
        "metrics": _jsonable(report.metrics),
        "findings": [
            {"rule": f.rule, "severity": f.severity, "detail": f.detail, "matched": f.span}
            for f in report.findings
        ],
    }


def _doc_path(corpus, document_id: str) -> str | None:
    p = Path(corpus.documents.get(document_id, {}).get("path", ""))
    return str(p) if p.is_file() else None


def _jsonable(value: Any) -> Any:
    """numpy scalars, tuples and enums, made safe for JSON."""
    return json.loads(json.dumps(value, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
