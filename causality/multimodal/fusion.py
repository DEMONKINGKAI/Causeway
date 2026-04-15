"""
Multimodal Fusion for Causal Analysis.

Combines embeddings from multiple modalities (tabular, text, image, time series)
into a unified representation for causal inference.

Fusion strategies:
  - Concatenation: Simply stack embeddings [e_tab | e_text | e_img | e_ts]
  - Weighted: Learnable weights per modality
  - Attention: Cross-modal attention to weight modality importance
  - Bottleneck: Project each modality to a shared latent space

The fused embedding is then used as:
  - Covariates in causal adjustment (backdoor adjustment)
  - Features for treatment effect heterogeneity (CATE)
  - Input for causal discovery algorithms
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from causality.multimodal.base import BaseEncoder


class MultimodalFusion:
    """
    Fuses embeddings from multiple modalities into a single causal feature vector.

    Parameters
    ----------
    encoders : dict
        {modality_name: BaseEncoder} — one encoder per modality.
    fusion_method : str
        How to combine modality embeddings:
          - 'concat': Concatenate all embeddings
          - 'mean': Average all embeddings (requires same dim)
          - 'attention': Weighted combination with learned attention

    Example
    -------
    >>> fusion = MultimodalFusion({
    ...     "tabular": TabularEncoder(),
    ...     "text": TextEncoder(),
    ... }, fusion_method="concat")
    >>> fusion.fit({"tabular": df, "text": texts})
    >>> features = fusion.transform({"tabular": df_new, "text": texts_new})
    """

    def __init__(
        self,
        encoders: Dict[str, BaseEncoder],
        fusion_method: str = "concat",
        output_dim: Optional[int] = None,
    ):
        if fusion_method not in ("concat", "mean", "attention"):
            raise ValueError(f"Unknown fusion_method: {fusion_method}")
        self.encoders = encoders
        self.fusion_method = fusion_method
        self.output_dim = output_dim

        self._attention_weights: Optional[np.ndarray] = None
        self._projection: Optional[Any] = None
        self._fitted = False

    def fit(self, modality_data: Dict[str, Any]) -> "MultimodalFusion":
        """
        Fit all encoders on their respective modality data.

        Parameters
        ----------
        modality_data : dict
            {modality_name: raw_data} — data for each modality.
        """
        for modality, encoder in self.encoders.items():
            if modality in modality_data:
                encoder.fit(modality_data[modality])

        if self.fusion_method == "attention":
            # Initialize uniform attention weights
            n_modalities = len(self.encoders)
            self._attention_weights = np.ones(n_modalities) / n_modalities

        # Fit output projection if needed
        if self.output_dim is not None:
            from sklearn.decomposition import PCA
            sample_fusion = self._fuse_embeddings(
                {m: enc.transform(modality_data[m]) for m, enc in self.encoders.items() if m in modality_data}
            )
            n_comp = min(self.output_dim, sample_fusion.shape[1], sample_fusion.shape[0] - 1)
            self._projection = PCA(n_components=n_comp)
            self._projection.fit(sample_fusion)

        self._fitted = True
        return self

    def transform(self, modality_data: Dict[str, Any]) -> np.ndarray:
        """
        Encode and fuse all modalities.

        Parameters
        ----------
        modality_data : dict
            {modality_name: raw_data}

        Returns
        -------
        np.ndarray of shape (n_samples, fused_dim)
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")

        embeddings = {}
        for modality, encoder in self.encoders.items():
            if modality in modality_data:
                embeddings[modality] = encoder.transform(modality_data[modality])

        fused = self._fuse_embeddings(embeddings)

        if self._projection is not None:
            fused = self._projection.transform(fused)

        return fused

    def fit_transform(self, modality_data: Dict[str, Any]) -> np.ndarray:
        return self.fit(modality_data).transform(modality_data)

    def _fuse_embeddings(self, embeddings: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine modality embeddings using the specified fusion strategy."""
        if not embeddings:
            raise ValueError("No embeddings to fuse.")

        emb_list = list(embeddings.values())

        if self.fusion_method == "concat":
            return np.hstack(emb_list)

        elif self.fusion_method == "mean":
            # Normalize each embedding to unit norm, then average
            normed = [e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8) for e in emb_list]
            return np.mean(normed, axis=0)

        elif self.fusion_method == "attention":
            weights = self._attention_weights[:len(emb_list)]
            weights = weights / weights.sum()
            # Normalize dims if needed by padding/truncating to min dim
            min_dim = min(e.shape[1] for e in emb_list)
            truncated = [e[:, :min_dim] for e in emb_list]
            weighted = sum(w * e for w, e in zip(weights, truncated))
            return weighted

    @property
    def embedding_dim(self) -> int:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        if self.output_dim is not None:
            return self.output_dim
        if self.fusion_method == "concat":
            return sum(enc.embedding_dim for enc in self.encoders.values())
        else:
            return min(enc.embedding_dim for enc in self.encoders.values())

    def to_dataframe(self, modality_data: Dict[str, Any], prefix: str = "feat") -> pd.DataFrame:
        """
        Return fused embeddings as a named DataFrame (useful for causal adjustment).
        """
        embeddings = self.transform(modality_data)
        columns = [f"{prefix}_{i}" for i in range(embeddings.shape[1])]
        return pd.DataFrame(embeddings, columns=columns)
