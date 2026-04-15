"""
LiNGAM: Linear Non-Gaussian Acyclic Model for causal discovery.

LiNGAM (Shimizu et al., 2006) exploits the non-Gaussianity of noise
to identify the causal ordering uniquely (unlike Gaussian-based methods
which only identify the Markov equivalence class).

Assumptions:
  1. Data generating process is linear: X = B^T X + e
  2. Noise terms e_i are mutually independent
  3. At most one noise variable is Gaussian

The key insight: for additive noise models with non-Gaussian noise,
the causal direction is identifiable from the joint distribution.

Algorithm (DirectLiNGAM):
  1. Find the variable X_j with no causes: its residuals after regressing
     on others should be most independent (measured by entropy/kurtosis).
  2. Remove X_j from the dataset, repeat.
  3. Build the causal ordering and estimate B.

Reference: Shimizu, S., et al. (2006). A Linear Non-Gaussian Acyclic Model
for Causal Discovery. JMLR 7, 2003–2030.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from causality.core.dag import DAG


class LiNGAM:
    """
    DirectLiNGAM causal discovery algorithm.

    Works for continuous data with non-Gaussian noise and linear relationships.

    Parameters
    ----------
    measure : str
        Independence measure. Options:
          - 'entropy': Differential entropy (via kernel density)
          - 'kurtosis': Excess kurtosis (fast, less accurate)
          - 'hsic': Hilbert-Schmidt Independence Criterion
    threshold : float
        Edge weight threshold below which edges are pruned.

    Example
    -------
    >>> lingam = LiNGAM()
    >>> dag = lingam.fit(data)
    >>> print(lingam.causal_order_)
    """

    def __init__(
        self,
        measure: str = "kurtosis",
        threshold: float = 0.1,
    ):
        if measure not in ("entropy", "kurtosis", "hsic"):
            raise ValueError(f"Unknown measure: {measure}. Choose 'entropy', 'kurtosis', or 'hsic'.")
        self.measure = measure
        self.threshold = threshold

        self.causal_order_: Optional[List[str]] = None
        self.B_est_: Optional[np.ndarray] = None
        self.variables_: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Independence measures
    # ------------------------------------------------------------------

    def _entropy(self, x: np.ndarray) -> float:
        """Estimate differential entropy via kernel density estimation."""
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(x)
        log_p = kde.logpdf(x)
        return -np.mean(log_p)

    def _mutual_information_residual(self, x: np.ndarray, r: np.ndarray) -> float:
        """
        Measure dependence between x and residual r.
        Uses kernel-based entropy estimate.
        """
        H_r = self._entropy(r)
        # Lower H(r | x) means more dependence
        # Approximate via binning
        n_bins = max(5, int(np.sqrt(len(x))))
        x_bins = pd.cut(x, bins=n_bins, labels=False)
        H_r_given_x = 0.0
        for b in range(n_bins):
            mask = x_bins == b
            if mask.sum() > 1:
                p_b = mask.mean()
                H_r_given_x += p_b * self._entropy(r[mask])
        return H_r - H_r_given_x

    def _kurtosis_independence(self, x: np.ndarray, r: np.ndarray) -> float:
        """
        Fast independence measure using normalized kurtosis.
        Returns |kurt(r) - kurt(x)| — we want small values for root nodes.
        The root (exogenous) variable's residuals after projection onto
        other variables should be close to the original distribution.
        """
        return abs(stats.kurtosis(r, fisher=True))

    def _hsic(self, x: np.ndarray, y: np.ndarray, sigma: float = 1.0) -> float:
        """
        Hilbert-Schmidt Independence Criterion (HSIC).
        HSIC = 0 iff X and Y are independent (for universal kernels).
        """
        n = len(x)
        if n > 500:
            # Subsample for speed
            idx = np.random.choice(n, 500, replace=False)
            x, y = x[idx], y[idx]
            n = 500

        def rbf_kernel(v: np.ndarray) -> np.ndarray:
            diff = v[:, None] - v[None, :]
            return np.exp(-0.5 * diff**2 / sigma**2)

        Kx = rbf_kernel(x)
        Ky = rbf_kernel(y)
        H = np.eye(n) - np.ones((n, n)) / n
        return float(np.trace(Kx @ H @ Ky @ H)) / (n - 1)**2

    # ------------------------------------------------------------------
    # Residual computation
    # ------------------------------------------------------------------

    def _regress_out(self, target: np.ndarray, covariates: np.ndarray) -> np.ndarray:
        """
        Return residuals of target after regressing on covariates (OLS).
        """
        if covariates.ndim == 1:
            covariates = covariates[:, None]
        n, p = covariates.shape
        # OLS: beta = (Z'Z)^{-1} Z' y
        Z = np.column_stack([covariates, np.ones(n)])
        try:
            beta = np.linalg.lstsq(Z, target, rcond=None)[0]
            return target - Z @ beta
        except np.linalg.LinAlgError:
            return target

    # ------------------------------------------------------------------
    # Find root variable
    # ------------------------------------------------------------------

    def _independence_score(self, residual: np.ndarray, x: np.ndarray) -> float:
        """
        Score measuring independence between x and residual.
        Lower score = more independent = more likely to be a root.
        """
        if self.measure == "entropy":
            return self._mutual_information_residual(x, residual)
        elif self.measure == "kurtosis":
            return self._kurtosis_independence(x, residual)
        elif self.measure == "hsic":
            return self._hsic(x, residual)

    def _find_root(self, X: np.ndarray, variable_names: List[str]) -> int:
        """
        Find the variable that is most likely to have no causes (root node).

        For each candidate variable x_j:
          - Regress all other variables on x_j
          - Measure independence of x_j with its own residuals after
            regressing out the influence of other variables

        The root variable's residuals should be maximally independent.
        """
        n, d = X.shape
        scores = []

        for j in range(d):
            x_j = X[:, j]

            # Regress x_j on all other variables
            others = np.delete(X, j, axis=1)
            if others.shape[1] > 0:
                residual_j = self._regress_out(x_j, others)
            else:
                residual_j = x_j

            # Sum of independence scores between residual_j and all others
            total_score = 0.0
            for k in range(d):
                if k != j:
                    x_k = X[:, k]
                    # Regress x_k on x_j residual
                    r_k = self._regress_out(x_k, residual_j[:, None])
                    if self.measure == "hsic":
                        total_score += self._hsic(residual_j, r_k)
                    else:
                        total_score += abs(np.corrcoef(residual_j, r_k)[0, 1])

            scores.append(total_score)

        return int(np.argmin(scores))

    # ------------------------------------------------------------------
    # Main fit
    # ------------------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> DAG:
        """
        Run DirectLiNGAM on observational data.

        Parameters
        ----------
        data : pd.DataFrame
            Continuous observational data.

        Returns
        -------
        DAG : Learned causal structure.
        """
        variables = list(data.columns)
        n, d = data.shape
        X = data.values.astype(float)

        # Standardize
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        remaining_vars = list(range(d))
        causal_order_idx = []
        X_remaining = X.copy()

        # Iteratively find root and remove
        while len(remaining_vars) > 1:
            # Find root among remaining variables
            root_local = self._find_root(X_remaining, [variables[i] for i in remaining_vars])
            root_global = remaining_vars[root_local]
            causal_order_idx.append(root_global)

            # Remove root variable and regress it out from others
            x_root = X_remaining[:, root_local]
            new_X = np.delete(X_remaining, root_local, axis=1)

            # Regress out root variable's influence
            for k in range(new_X.shape[1]):
                coef = np.cov(x_root, new_X[:, k])[0, 1] / (np.var(x_root) + 1e-8)
                new_X[:, k] -= coef * x_root

            X_remaining = new_X
            remaining_vars = [v for i, v in enumerate(remaining_vars) if i != root_local]

        causal_order_idx.append(remaining_vars[0])
        self.causal_order_ = [variables[i] for i in causal_order_idx]

        # Estimate B matrix (regression coefficients)
        B = self._estimate_B(X, causal_order_idx)
        B[np.abs(B) < self.threshold] = 0
        self.B_est_ = B
        self.variables_ = variables

        # Build DAG
        dag = DAG(nodes=variables)
        for i, cause_idx in enumerate(causal_order_idx):
            for j, effect_idx in enumerate(causal_order_idx):
                if j > i and B[effect_idx, cause_idx] != 0:
                    try:
                        dag.add_edge(variables[cause_idx], variables[effect_idx])
                    except ValueError:
                        pass

        return dag

    def _estimate_B(self, X: np.ndarray, causal_order: List[int]) -> np.ndarray:
        """
        Estimate the coefficient matrix B where X_j = Σ_k B_{jk} X_k + e_j,
        summing over k that precede j in the causal order.
        """
        d = X.shape[1]
        B = np.zeros((d, d))

        for i, j in enumerate(causal_order):
            # Parents of j are all variables preceding it in causal order
            parents_idx = causal_order[:i]
            if parents_idx:
                parents = X[:, parents_idx]
                coefs = np.linalg.lstsq(parents, X[:, j], rcond=None)[0]
                for k, parent_idx in enumerate(parents_idx):
                    B[j, parent_idx] = coefs[k]

        return B

    @property
    def adjacency_matrix(self) -> Optional[np.ndarray]:
        return self.B_est_

    def adjacency_df(self) -> Optional[pd.DataFrame]:
        if self.B_est_ is None or self.variables_ is None:
            return None
        return pd.DataFrame(self.B_est_, index=self.variables_, columns=self.variables_)
