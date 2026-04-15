"""
Text encoder for causal modeling.

Converts text documents into dense embeddings suitable for causal analysis.

Backends (in order of preference / availability):
  1. Sentence Transformers (semantic embeddings via BERT/MPNet)
  2. TF-IDF + SVD (Latent Semantic Analysis) — no GPU required
  3. Bag-of-words with PCA

The text embedding can represent:
  - Free-text treatment descriptions
  - Narrative covariates (e.g., clinical notes)
  - Outcome descriptions
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np

from causality.multimodal.base import BaseEncoder


class TextEncoder(BaseEncoder):
    """
    Text encoder producing fixed-size embeddings.

    Parameters
    ----------
    method : str
        Encoding method: 'sbert', 'tfidf_svd', or 'bow'.
    model_name : str
        For SBERT: huggingface model name (e.g., 'all-MiniLM-L6-v2').
    embedding_dim : int
        Target embedding dimension. Ignored for SBERT (uses model's native dim).
    max_features : int
        For TF-IDF: maximum vocabulary size.
    """

    def __init__(
        self,
        method: str = "tfidf_svd",
        model_name: str = "all-MiniLM-L6-v2",
        embedding_dim: int = 64,
        max_features: int = 10_000,
    ):
        if method not in ("sbert", "tfidf_svd", "bow"):
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.model_name = model_name
        self._embedding_dim = embedding_dim
        self.max_features = max_features

        self._model = None
        self._tfidf = None
        self._svd = None
        self._fitted = False

    def fit(self, texts: List[str]) -> "TextEncoder":
        """Fit the text encoder."""
        texts = [str(t) for t in texts]

        if self.method == "sbert":
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                self._fitted = True
                # SBERT doesn't need fitting — encode now to get dim
                test_emb = self._model.encode(["test"], show_progress_bar=False)
                self._actual_dim = test_emb.shape[1]
            except ImportError:
                import warnings
                warnings.warn(
                    "sentence-transformers not installed. Falling back to tfidf_svd.",
                    UserWarning,
                )
                self.method = "tfidf_svd"

        if self.method in ("tfidf_svd", "bow"):
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.decomposition import TruncatedSVD

            self._tfidf = TfidfVectorizer(
                max_features=self.max_features,
                stop_words="english",
                ngram_range=(1, 2),
            )
            tfidf_matrix = self._tfidf.fit_transform(texts)

            n_components = min(self._embedding_dim, tfidf_matrix.shape[1] - 1, len(texts) - 1)
            n_components = max(n_components, 1)

            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            self._svd.fit(tfidf_matrix)
            self._actual_dim = n_components
            self._fitted = True

        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        texts = [str(t) for t in texts]

        if self.method == "sbert" and self._model is not None:
            return self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        # TF-IDF + SVD
        tfidf_matrix = self._tfidf.transform(texts)
        return self._svd.transform(tfidf_matrix)

    @property
    def embedding_dim(self) -> int:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        return self._actual_dim
