"""Runtime configuration. Everything is overridable by environment variable so
the same code runs offline for a demo and against the Claude API for real use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


@dataclass
class Settings:
    # --- paths -----------------------------------------------------------
    root: Path = ROOT
    documents_dir: Path = ROOT / "data" / "documents"
    index_dir: Path = ROOT / "data" / "index"
    figures_dir: Path = ROOT / "data" / "index" / "figures"
    screenshots_dir: Path = ROOT / "screenshots"

    # --- ingestion -------------------------------------------------------
    chunk_chars: int = _env_int("DOCULENS_CHUNK_CHARS", 700)
    chunk_overlap: int = _env_int("DOCULENS_CHUNK_OVERLAP", 120)
    figure_min_area: float = 8000.0  # pt^2, below this a drawing cluster is not a figure
    figure_render_dpi: int = _env_int("DOCULENS_FIGURE_DPI", 150)

    # --- retrieval -------------------------------------------------------
    embedding_backend: str = _env("DOCULENS_EMBEDDINGS", "hf")  # hf | lsa
    embedding_dim: int = _env_int("DOCULENS_EMBED_DIM", 256)
    hf_model: str = _env("DOCULENS_HF_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    top_k: int = _env_int("DOCULENS_TOP_K", 5)
    min_relevance: float = _env_float("DOCULENS_MIN_RELEVANCE", 0.08)

    # --- generation ------------------------------------------------------
    # extractive = fully offline, deterministic, evidence-only composition.
    # anthropic  = Claude (needs `pip install anthropic` + a credential).
    # ollama     = a local model served by Ollama.
    llm_backend: str = _env("DOCULENS_LLM", "extractive")
    anthropic_model: str = _env("DOCULENS_ANTHROPIC_MODEL", "claude-opus-5")
    anthropic_max_tokens: int = _env_int("DOCULENS_MAX_TOKENS", 4000)
    ollama_model: str = _env("DOCULENS_OLLAMA_MODEL", "gemma3:12b")  # text + vision
    ollama_num_ctx: int = _env_int("DOCULENS_OLLAMA_CTX", 8192)

    # --- guardrails ------------------------------------------------------
    grounding_threshold: float = _env_float("DOCULENS_GROUNDING", 0.32)
    min_supported_ratio: float = _env_float("DOCULENS_MIN_SUPPORTED", 0.5)
    redact_sensitive: bool = _env("DOCULENS_REDACT", "1") == "1"

    # --- routing ---------------------------------------------------------
    router_mode: str = _env("DOCULENS_ROUTER", "heuristic")  # heuristic | llm | hybrid
    # additive = every question gets the full unified search, and the route adds
    #            the table/figure specialist's reading on top of it
    # replace  = the route replaces the search with the specialist plus a small
    #            text search (the Phase 1 design)
    specialist_mode: str = _env("DOCULENS_SPECIALISTS", "additive")

    aliases: dict[str, str] = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        for p in (self.documents_dir, self.index_dir, self.figures_dir, self.screenshots_dir):
            p.mkdir(parents=True, exist_ok=True)


SETTINGS = Settings()
SETTINGS.ensure_dirs()
