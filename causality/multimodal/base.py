"""
Base encoder interface for multimodal causal inputs.

All encoders transform raw modality data into a fixed-dimensional
embedding vector suitable for causal analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseEncoder(ABC):
    """
    Abstract base class for multimodal encoders.

    Each encoder converts a specific data modality into a
    numpy array of shape (n_samples, embedding_dim).
    """

    @abstractmethod
    def fit(self, data: Any) -> "BaseEncoder":
        """Fit the encoder to training data."""
        ...

    @abstractmethod
    def transform(self, data: Any) -> np.ndarray:
        """Encode data into embedding vectors."""
        ...

    def fit_transform(self, data: Any) -> np.ndarray:
        return self.fit(data).transform(data)

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of output embeddings."""
        ...
