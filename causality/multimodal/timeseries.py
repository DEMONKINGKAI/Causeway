"""
Time series encoder for causal modeling.

Converts multivariate time series into fixed-size embeddings.

Methods:
  - Statistical features: mean, std, autocorrelation, trend, seasonality
  - Rocket: Random Convolutional Kernel Transform (fast, accurate)
  - TSFreshFeatures: comprehensive feature extraction

Time series data can represent:
  - Lagged causes (Granger causality context)
  - Temporal treatment exposures
  - Longitudinal outcome trajectories
"""

from __future__ import annotations

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from causality.multimodal.base import BaseEncoder


class TimeSeriesEncoder(BaseEncoder):
    """
    Encoder for time series data.

    Parameters
    ----------
    method : str
        Feature extraction method: 'statistical', 'rocket', or 'lag_features'.
    embedding_dim : int, optional
        Target embedding dim. If None, uses all extracted features.
    lag_order : int
        Number of lags to include for lag_features method.
    """

    def __init__(
        self,
        method: str = "statistical",
        embedding_dim: Optional[int] = None,
        lag_order: int = 5,
    ):
        if method not in ("statistical", "rocket", "lag_features"):
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self._embedding_dim = embedding_dim
        self.lag_order = lag_order

        self._pca = None
        self._rocket = None
        self._fitted = False
        self._actual_dim: Optional[int] = None

    def fit(self, series_list: List[np.ndarray]) -> "TimeSeriesEncoder":
        """
        Fit encoder.

        Parameters
        ----------
        series_list : list of np.ndarray
            Each element is a time series of shape (T,) or (T, d).
        """
        if self.method == "rocket":
            try:
                from sktime.transformations.panel.rocket import Rocket
                # Convert to sktime format
                panel = self._to_sktime_format(series_list)
                self._rocket = Rocket(num_kernels=1000, random_state=42)
                features = self._rocket.fit_transform(panel)
                self._actual_dim = features.shape[1]
            except ImportError:
                import warnings
                warnings.warn("sktime not available. Falling back to statistical features.", UserWarning)
                self.method = "statistical"

        if self.method in ("statistical", "lag_features"):
            # Compute features on sample to get dim
            sample_features = np.array([self._extract_features(s) for s in series_list[:5]])
            self._actual_dim = sample_features.shape[1]

        if self._embedding_dim is not None and self._embedding_dim < self._actual_dim:
            from sklearn.decomposition import PCA
            all_features = self._encode_batch(series_list)
            n_comp = min(self._embedding_dim, len(series_list) - 1, all_features.shape[1])
            self._pca = PCA(n_components=n_comp)
            self._pca.fit(all_features)
            self._actual_dim = n_comp

        self._fitted = True
        return self

    def transform(self, series_list: List[np.ndarray]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        embeddings = self._encode_batch(series_list)
        if self._pca is not None:
            embeddings = self._pca.transform(embeddings)
        return embeddings

    def _encode_batch(self, series_list: List[np.ndarray]) -> np.ndarray:
        if self.method == "rocket" and self._rocket is not None:
            panel = self._to_sktime_format(series_list)
            return self._rocket.transform(panel).values

        return np.array([self._extract_features(s) for s in series_list])

    def _extract_features(self, series: np.ndarray) -> np.ndarray:
        """Extract statistical and temporal features from a time series."""
        series = np.atleast_1d(np.array(series, dtype=float))
        if series.ndim == 1:
            series = series[:, None]
        T, d = series.shape

        features = []
        for col in range(d):
            x = series[:, col]
            x_clean = x[~np.isnan(x)]
            if len(x_clean) == 0:
                x_clean = np.zeros(1)

            if self.method == "statistical":
                feat = self._statistical_features(x_clean)
            else:  # lag_features
                feat = self._lag_features(x_clean)
            features.append(feat)

        return np.concatenate(features)

    def _statistical_features(self, x: np.ndarray) -> np.ndarray:
        """Comprehensive statistical feature set."""
        from scipy import stats as sp_stats
        n = len(x)
        features = [
            np.mean(x),
            np.std(x),
            np.min(x),
            np.max(x),
            np.median(x),
            np.percentile(x, 25),
            np.percentile(x, 75),
            sp_stats.skew(x) if n > 2 else 0.0,
            sp_stats.kurtosis(x) if n > 3 else 0.0,
            # Trend (slope)
            np.polyfit(np.arange(n), x, 1)[0] if n > 1 else 0.0,
            # Energy
            np.mean(x ** 2),
            # Autocorrelation at lag 1
            np.corrcoef(x[:-1], x[1:])[0, 1] if n > 2 else 0.0,
            # Autocorrelation at lag 2
            np.corrcoef(x[:-2], x[2:])[0, 1] if n > 3 else 0.0,
            # Zero crossings
            np.sum(np.diff(np.sign(x - np.mean(x))) != 0) / max(n - 1, 1),
            # Sample entropy (approximate)
            float(np.log(np.std(x) + 1e-8)),
        ]
        return np.array(features, dtype=float)

    def _lag_features(self, x: np.ndarray) -> np.ndarray:
        """Lag-based features for autoregressive causal modeling."""
        n = len(x)
        features = [np.mean(x), np.std(x)]

        # Add lagged values (averaged over the series)
        for lag in range(1, min(self.lag_order + 1, n)):
            features.append(np.mean(x[lag:] * x[:-lag]))  # Cross-correlation at lag

        # Pad if series too short
        while len(features) < 2 + self.lag_order:
            features.append(0.0)

        return np.array(features, dtype=float)

    def _to_sktime_format(self, series_list: List[np.ndarray]):
        """Convert list of arrays to sktime panel format."""
        rows = []
        for s in series_list:
            s = np.atleast_1d(s)
            rows.append(pd.Series(s))
        return pd.DataFrame({"dim_0": rows})

    @property
    def embedding_dim(self) -> int:
        if self._actual_dim is None:
            raise RuntimeError("Call fit() first.")
        return self._actual_dim


# ------------------------------------------------------------------
# Granger Causality (time series-specific)
# ------------------------------------------------------------------

class GrangerCausalityTest:
    """
    Granger causality test: does X help predict Y beyond Y's own history?

    X Granger-causes Y if P(Y_t | Y_{t-1}, ..., X_{t-1}, ...) ≠ P(Y_t | Y_{t-1}, ...)

    Note: Granger causality ≠ true causality. It measures predictive causality.
    Use for hypothesis generation, then validate with do-calculus.
    """

    def __init__(self, max_lag: int = 5, alpha: float = 0.05):
        self.max_lag = max_lag
        self.alpha = alpha

    def test(self, data: pd.DataFrame, cause: str, effect: str) -> dict:
        """
        Test whether `cause` Granger-causes `effect`.

        Returns dict with p-values, F-statistics, and verdict.
        """
        try:
            from statsmodels.tsa.stattools import grangercausalitytests
        except ImportError:
            raise ImportError("statsmodels required: pip install statsmodels")

        xy_data = data[[effect, cause]].dropna()
        results = grangercausalitytests(xy_data, maxlag=self.max_lag, verbose=False)

        # Collect F-test p-values for each lag
        p_values = {lag: res[0]["ssr_ftest"][1] for lag, res in results.items()}
        min_p = min(p_values.values())

        return {
            "cause": cause,
            "effect": effect,
            "p_values_by_lag": p_values,
            "min_p_value": min_p,
            "granger_causes": min_p < self.alpha,
            "note": "Granger causality ≠ true causality. Use do-calculus for identification.",
        }
