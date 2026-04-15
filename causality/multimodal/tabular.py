"""
Tabular data encoder for causal modeling.

Handles:
  - Numerical features: standardization + optional PCA
  - Categorical features: one-hot or learned embeddings
  - Missing values: mean/mode imputation

Output: dense embedding of shape (n_samples, embedding_dim)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from causality.multimodal.base import BaseEncoder


class TabularEncoder(BaseEncoder):
    """
    Encoder for mixed tabular data (numerical + categorical).

    Parameters
    ----------
    numerical_cols : list of str, optional
        Columns to treat as numerical. If None, auto-detected.
    categorical_cols : list of str, optional
        Columns to treat as categorical. If None, auto-detected.
    embedding_dim : int, optional
        Target embedding dimension after PCA. If None, no PCA applied.
    handle_missing : str
        Strategy for missing values: 'mean' (numerical), 'most_frequent' (categorical).
    """

    def __init__(
        self,
        numerical_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        embedding_dim: Optional[int] = None,
        handle_missing: str = "mean",
    ):
        self.numerical_cols = numerical_cols
        self.categorical_cols = categorical_cols
        self._embedding_dim = embedding_dim
        self.handle_missing = handle_missing

        self._num_scaler = StandardScaler()
        self._cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self._num_imputer = SimpleImputer(strategy="mean")
        self._cat_imputer = SimpleImputer(strategy="most_frequent")
        self._pca: Optional[PCA] = None
        self._fitted = False
        self._actual_dim: Optional[int] = None

    def fit(self, data: pd.DataFrame) -> "TabularEncoder":
        """Fit the encoder to training data."""
        data = pd.DataFrame(data)

        # Auto-detect column types
        if self.numerical_cols is None:
            self.numerical_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if self.categorical_cols is None:
            self.categorical_cols = data.select_dtypes(exclude=[np.number]).columns.tolist()

        # Fit numerical pipeline
        if self.numerical_cols:
            num_data = data[self.numerical_cols].values
            num_data = self._num_imputer.fit_transform(num_data)
            self._num_scaler.fit(num_data)

        # Fit categorical pipeline
        if self.categorical_cols:
            cat_data = data[self.categorical_cols].astype(str).values
            cat_data = self._cat_imputer.fit_transform(cat_data)
            self._cat_encoder.fit(cat_data)

        # Compute actual embedding dim
        n_num = len(self.numerical_cols) if self.numerical_cols else 0
        n_cat = len(self._cat_encoder.get_feature_names_out()) if self.categorical_cols else 0
        total_dim = n_num + n_cat
        self._actual_dim = total_dim

        # Fit PCA if requested
        if self._embedding_dim is not None and self._embedding_dim < total_dim:
            embedded = self._encode_raw(data)
            self._pca = PCA(n_components=self._embedding_dim)
            self._pca.fit(embedded)
            self._actual_dim = self._embedding_dim

        self._fitted = True
        return self

    def _encode_raw(self, data: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.numerical_cols:
            num = data[self.numerical_cols].values.astype(float)
            num = self._num_imputer.transform(num)
            num = self._num_scaler.transform(num)
            parts.append(num)
        if self.categorical_cols:
            cat = data[self.categorical_cols].astype(str).values
            cat = self._cat_imputer.transform(cat)
            cat = self._cat_encoder.transform(cat)
            parts.append(cat)
        if not parts:
            return np.zeros((len(data), 1))
        return np.hstack(parts)

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        data = pd.DataFrame(data)
        embedding = self._encode_raw(data)
        if self._pca is not None:
            embedding = self._pca.transform(embedding)
        return embedding

    @property
    def embedding_dim(self) -> int:
        if self._actual_dim is None:
            raise RuntimeError("Call fit() first.")
        return self._actual_dim
