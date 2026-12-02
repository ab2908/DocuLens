"""Support code for the backend (doculens/api): collections, ingestion of
uploaded PDFs, and page rendering with the cited region highlighted.

Kept free of Streamlit imports so it can be tested and reused on its own.

Three collections exist side by side:

  sample   data/documents + data/index. The three synthetic PDFs the
           24-question benchmark is written against. Never modified by uploads,
           so the benchmark numbers stay reproducible.
  real     data/real/documents + data/real/index. Real-world PDFs and the
           benchmark in benchmark/questions_real.json.
  uploads  data/workspace/documents + data/workspace/index. Whatever the user
           uploads through the app; re-indexed as a whole on each upload.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import replace
from pathlib import Path

from .config import SETTINGS, Settings

# where uploads live; overridable so tests can use a throwaway folder
WORKSPACE = Path(os.environ.get("DOCULENS_WORKSPACE", SETTINGS.root / "data" / "workspace"))

COLLECTIONS = {
    "sample": "Sample corpus (synthetic benchmark)",
    "real": "Real documents (real-PDF benchmark)",
    "uploads": "My uploads",
}

# the benchmark written against each collection
BENCHMARKS = {
    "sample": SETTINGS.root / "benchmark" / "questions.json",
    "real": SETTINGS.root / "benchmark" / "questions_real.json",
}

# every question set: name -> (collection it is asked against, file, description)
QUESTION_SETS = {
    "sample": ("sample", BENCHMARKS["sample"], "Synthetic corpus, 24 questions"),
    "real": ("real", BENCHMARKS["real"], "Real documents, design set"),
    "heldout": ("real", SETTINGS.root / "benchmark" / "questions_heldout.json", "Real documents, held-out set"),
    "unseen": ("real", SETTINGS.root / "benchmark" / "questions_unseen.json", "Unseen research paper"),
}


def collection_settings(name: str) -> Settings:
    if name == "sample":
        return SETTINGS
    if name in ("uploads", "real"):
        base = WORKSPACE if name == "uploads" else SETTINGS.root / "data" / "real"
        ws = replace(
            SETTINGS,
            documents_dir=base / "documents",
            index_dir=base / "index",
            figures_dir=base / "index" / "figures",
        )
        for p in (ws.documents_dir, ws.index_dir, ws.figures_dir):
            p.mkdir(parents=True, exist_ok=True)
        return ws
    raise ValueError("unknown collection %r" % name)


def results_filename(backend: str, tag: str = "sample", specialists: str | None = None) -> str:
    """Benchmark results file for a question set, generation backend and
    specialist mode, e.g. results.json, results_real_ollama.json,
    results_real_replace_ollama.json. Runs in the default (additive) mode keep
    the short names the app reads."""
    mode = specialists or SETTINGS.specialist_mode
    base = "results" if tag == "sample" else "results_%s" % tag
    if mode != "additive":
        base += "_" + mode
    return base + ".json" if backend == "extractive" else "%s_%s.json" % (base, backend)


def index_signature(settings: Settings) -> float:
    """Changes whenever the collection is re-indexed; used as a cache key."""
    p = Path(settings.index_dir) / "documents.json"
    return p.stat().st_mtime if p.exists() else 0.0


def safe_filename(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._") or "document"
    return stem[:80] + ".pdf"


def check_pdf(data: bytes) -> str | None:
    """Return a reason the file cannot be indexed, or None if it looks usable."""
    import fitz

    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - any parse failure means unusable
        return "not a readable PDF (%s)" % str(exc)[:80]
    try:
        if doc.needs_pass:
            return "password-protected"
        if doc.page_count == 0:
            return "has no pages"
        chars = sum(len(page.get_text("text").strip()) for page in doc)
        if chars < 20:
            return "has no extractable text (probably scanned; OCR is not supported)"
    finally:
        doc.close()
    return None


def save_upload(settings: Settings, name: str, data: bytes) -> Path:
    out = Path(settings.documents_dir) / safe_filename(name)
    out.write_bytes(data)
    return out


def remove_document(settings: Settings, filename: str) -> None:
    p = Path(settings.documents_dir) / filename
    if p.exists():
        p.unlink()


def build_index(settings: Settings):
    """Re-index every PDF in the collection's documents folder.

    Returns the list of IngestReports, or [] if the folder is empty (in which
    case any previous index is removed).
    """
    from .ingestion.indexer import Indexer

    pdfs = sorted(Path(settings.documents_dir).glob("*.pdf"))
    index_dir = Path(settings.index_dir)
    if index_dir.exists() and settings is not SETTINGS:
        shutil.rmtree(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    Path(settings.figures_dir).mkdir(parents=True, exist_ok=True)
    if not pdfs:
        return []
    corpus, reports, _chunks = Indexer(settings).ingest(pdfs)
    corpus.save(settings=settings)
    return reports


# --------------------------------------------------------------------------- #
# page rendering
# --------------------------------------------------------------------------- #
Rect = tuple[float, float, float, float]


def locate_text(pdf_path: str, page_number: int, text: str, max_words: int = 8) -> list[Rect]:
    """Find where a text chunk sits on its page.

    Text chunks are stored without coordinates, so search the page for the
    chunk's opening words, then its closing words, and box everything between.
    Returns [] if the words cannot be found (e.g. the chunk spans a column break).
    """
    import fitz

    def run(tokens: list[str]) -> list[str]:
        # The chunker writes list bullets as "- ", which is not what is drawn on
        # the page, so search only within a run of real words.
        out: list[str] = []
        for tok in tokens:
            if not any(ch.isalnum() for ch in tok):
                if out:
                    break
                continue
            out.append(tok)
            if len(out) == max_words:
                break
        return out

    words = text.split()
    head_words = run(words)
    if not head_words:
        return []
    head = " ".join(head_words)
    tail_words = list(reversed(run(list(reversed(words)))))
    tail = " ".join(tail_words) if len(words) > max_words else ""
    with fitz.open(pdf_path) as doc:
        if not 1 <= page_number <= doc.page_count:
            return []
        page = doc[page_number - 1]
        start = page.search_for(head)
        if not start:
            return []
        end = page.search_for(tail) if tail else []
        top = start[0]
        # a match that wraps onto the next line comes back as one rect per line;
        # the chunk ends at the lowest of them
        below = [r for r in end if r.y0 >= top.y0 - 1]
        bottom = max(below, key=lambda r: r.y1) if below else top
        region = fitz.Rect(top) | fitz.Rect(bottom)
        # Widen to the text blocks the match falls in, so the box covers the
        # paragraph's column rather than just the matched words, without
        # spilling into a neighbouring column on two-column layouts.
        for b in page.get_text("blocks"):
            br = fitz.Rect(b[:4])
            if br.intersects(region):
                region |= fitz.Rect(br.x0, region.y0, br.x1, region.y1)
        return [(region.x0 - 3, region.y0 - 3, region.x1 + 3, region.y1 + 3)]


def render_page(pdf_path: str, page_number: int, rects: tuple[Rect, ...] = (), dpi: int = 110) -> bytes:
    """PNG of one page with the given rectangles outlined. The PDF on disk is
    not modified; drawing happens on an in-memory copy of the page."""
    import fitz

    with fitz.open(pdf_path) as doc:
        page = doc[page_number - 1]
        for r in rects:
            rect = fitz.Rect(*r)
            page.draw_rect(rect, color=(0.95, 0.45, 0.05), fill=(1.0, 0.85, 0.3), fill_opacity=0.18, width=2)
        return page.get_pixmap(dpi=dpi).tobytes("png")


def page_count(pdf_path: str) -> int:
    import fitz

    with fitz.open(pdf_path) as doc:
        return doc.page_count
