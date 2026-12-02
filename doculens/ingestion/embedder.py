"""Knowledge layer, part two: semantic embeddings.

Two backends behind one interface:

  LSAEmbedder  TF-IDF over word and character n-grams reduced by truncated SVD,
               i.e. latent semantic analysis. Fitted on the indexed corpus, so
               it needs no model download and no network, and it is fully
               deterministic - the same corpus always yields the same vectors.
               It also keeps the sparse TF-IDF matrix around, which lets the
               retriever blend a dense score with a lexical one. On a corpus of
               a few hundred chunks that hybrid beats either signal alone,
               mostly because exact tokens like "IP54" or "epoch 80" matter more
               than distributional similarity at this scale.

  HFEmbedder   a sentence-transformers model, used when one is installed. Better
               semantics on a large corpus; needs the package and a download.

Set DOCULENS_EMBEDDINGS=hf to prefer the transformer backend.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from ..config import SETTINGS


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class BaseEmbedder:
    name = "base"
    dim = 0

    def fit(self, texts: list[str]) -> "BaseEmbedder":
        raise NotImplementedError

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def lexical_scores(self, query: str) -> np.ndarray | None:
        """Cosine similarity of the query against the fitted corpus in sparse
        term space, or None if the backend has no lexical view."""
        return None

    def save(self, path: Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path) -> "BaseEmbedder":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class LSAEmbedder(BaseEmbedder):
    name = "lsa"

    def __init__(self, dim: int = 256) -> None:
        self.target_dim = dim
        self.dim = dim
        self._word = None
        self._char = None
        self._svd = None
        self._corpus_sparse = None

    def fit(self, texts: list[str]) -> "LSAEmbedder":
        from scipy import sparse
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        # Word n-grams carry the topic; character n-grams make the retriever
        # robust to the token shapes that matter in technical documents
        # (IP54, 3.3 V, FY25, sk-live-...).
        self._word = TfidfVectorizer(
            sublinear_tf=True, ngram_range=(1, 2), min_df=1, lowercase=True
        )
        self._char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, lowercase=True
        )
        wm = self._word.fit_transform(texts)
        cm = self._char.fit_transform(texts)
        combined = sparse.hstack([wm, cm]).tocsr()
        self._corpus_sparse = combined

        max_dim = max(2, min(self.target_dim, combined.shape[0] - 1, combined.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=max_dim, random_state=0)
        self._svd.fit(combined)
        self.dim = max_dim
        return self

    def _sparse(self, texts: list[str]):
        from scipy import sparse

        return sparse.hstack(
            [self._word.transform(texts), self._char.transform(texts)]
        ).tocsr()

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._svd is None:
            raise RuntimeError("LSAEmbedder.fit must be called before encode")
        dense = self._svd.transform(self._sparse(texts))
        return _l2(np.asarray(dense, dtype="float32"))

    def lexical_scores(self, query: str) -> np.ndarray | None:
        if self._corpus_sparse is None:
            return None
        from sklearn.preprocessing import normalize

        q = normalize(self._sparse([query]))
        corpus = normalize(self._corpus_sparse)
        return np.asarray((corpus @ q.T).todense()).ravel().astype("float32")

    @property
    def explained_variance(self) -> float:
        if self._svd is None:
            return 0.0
        return float(self._svd.explained_variance_ratio_.sum())


class LexicalView:
    """Sparse TF-IDF over word and character n-grams, fitted on the corpus.

    The lexical half of hybrid retrieval. A dense model knows that "warranty"
    and "guarantee" are related; it does not reliably know that "IP54" in a
    question should land on the one row of a spec table that says IP54. Exact
    tokens like that are what this view scores.
    """

    def __init__(self) -> None:
        self._word = None
        self._char = None
        self._corpus = None

    def fit(self, texts: list[str]) -> "LexicalView":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        self._word = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, lowercase=True)
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, lowercase=True)
        self._word.fit(texts)
        self._char.fit(texts)
        self._corpus = normalize(self.transform(texts))
        return self

    def transform(self, texts: list[str]):
        from scipy import sparse

        return sparse.hstack([self._word.transform(texts), self._char.transform(texts)]).tocsr()

    def scores(self, query: str) -> np.ndarray | None:
        if self._corpus is None:
            return None
        from sklearn.preprocessing import normalize

        q = normalize(self.transform([query]))
        return np.asarray((self._corpus @ q.T).todense()).ravel().astype("float32")


class HFEmbedder(BaseEmbedder):
    """A sentence-transformers model for the dense half, plus a corpus-fitted
    TF-IDF view for the lexical half, so retrieval stays hybrid."""

    name = "hf"

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self._lexical: LexicalView | None = None

    def fit(self, texts: list[str]) -> "HFEmbedder":
        # the transformer is pre-trained; only the lexical view is fitted
        self._lexical = LexicalView().fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, batch_size=32, show_progress_bar=False)
        return _l2(np.asarray(vecs, dtype="float32"))

    def lexical_scores(self, query: str) -> np.ndarray | None:
        return self._lexical.scores(query) if self._lexical is not None else None

    def save(self, path: Path) -> None:
        # The model weights live in the Hugging Face cache; only its name and the
        # corpus-fitted lexical view need to be stored with the index.
        with open(path, "wb") as fh:
            pickle.dump(
                {"backend": "hf", "model_name": self.model_name, "lexical": self._lexical}, fh
            )


def build_embedder(settings=SETTINGS) -> BaseEmbedder:
    """Return the configured embedder, falling back to LSA with a note if the
    transformer backend was requested but is not installed."""
    if settings.embedding_backend == "hf":
        try:
            return HFEmbedder(settings.hf_model)
        except Exception as exc:
            import sys

            print(
                "warning: transformer embeddings unavailable (%s); falling back to LSA. "
                "Install sentence-transformers, or set DOCULENS_EMBEDDINGS=lsa to silence this."
                % str(exc)[:120],
                file=sys.stderr,
            )
    return LSAEmbedder(settings.embedding_dim)


def load_embedder(path: Path, settings=SETTINGS) -> BaseEmbedder:
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    if isinstance(obj, dict) and obj.get("backend") == "hf":
        embedder = HFEmbedder(obj["model_name"])
        embedder._lexical = obj.get("lexical")
        return embedder
    return obj
