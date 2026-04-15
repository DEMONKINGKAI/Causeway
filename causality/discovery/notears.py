"""
NOTEARS: Non-combinatorial Optimization via Trace Exponential and Augmented lagRangian
for Structure learning (Zheng et al., 2018).

NOTEARS reformulates DAG learning as a continuous optimization problem:

    min_W  (1/2n) ||X - XW||²_F + λ||W||₁
    subject to: h(W) = 0

where h(W) = tr(e^{W ∘ W}) - d = 0 is a smooth algebraic characterization of acyclicity.

The acyclicity constraint h(W) = 0 holds iff W corresponds to a DAG.

This eliminates the need for combinatorial search over DAG space.

Reference: Zheng, X., et al. (2018). DAGs with NO TEARS: Continuous Optimization
for Structure Learning. NeurIPS 2018.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from causality.core.dag import DAG


class NOTEARS:
    """
    NOTEARS algorithm for DAG structure learning.

    Solves:
        min_{W} (1/2n)||X - XW||²_F + λ||W||₁
        s.t.    h(W) = tr(e^{W∘W}) - d = 0

    via Augmented Lagrangian Method (ALM).

    Parameters
    ----------
    lambda1 : float
        L1 regularization coefficient (sparsity).
    max_iter : int
        Maximum outer (ALM) iterations.
    h_tol : float
        Tolerance for acyclicity constraint.
    rho_max : float
        Maximum penalty coefficient.
    threshold : float
        Edge weight threshold below which edges are pruned.
    """

    def __init__(
        self,
        lambda1: float = 0.1,
        max_iter: int = 100,
        h_tol: float = 1e-8,
        rho_max: float = 1e16,
        threshold: float = 0.3,
    ):
        self.lambda1 = lambda1
        self.max_iter = max_iter
        self.h_tol = h_tol
        self.rho_max = rho_max
        self.threshold = threshold

        self.W_est_: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # Acyclicity constraint
    # ------------------------------------------------------------------

    @staticmethod
    def _h(W: np.ndarray) -> float:
        """
        Acyclicity constraint: h(W) = tr(e^{W∘W}) - d.

        h(W) = 0  iff  W is a DAG adjacency matrix.
        Uses matrix exponential via eigenvalues for stability.
        """
        d = W.shape[0]
        M = W * W  # Element-wise square
        E = np.linalg.matrix_power(np.eye(d) + M / d, d)
        return np.trace(E) - d

    @staticmethod
    def _h_grad(W: np.ndarray) -> np.ndarray:
        """Gradient of h(W) with respect to W."""
        d = W.shape[0]
        M = W * W
        E = np.linalg.matrix_power(np.eye(d) + M / d, d)
        return E.T * W * 2  # Chain rule

    # ------------------------------------------------------------------
    # Loss function
    # ------------------------------------------------------------------

    def _loss(self, W: np.ndarray, X: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Compute least squares loss and gradient:
            L(W) = (1/2n)||X - XW||²_F

        Returns (loss_value, gradient)
        """
        n = X.shape[0]
        residual = X - X @ W
        loss = 0.5 / n * np.sum(residual ** 2)
        grad = -1.0 / n * X.T @ residual
        return loss, grad

    # ------------------------------------------------------------------
    # Augmented Lagrangian optimization
    # ------------------------------------------------------------------

    def _alm_step(
        self,
        W: np.ndarray,
        X: np.ndarray,
        rho: float,
        alpha: float,
        max_inner: int = 1000,
        lr: float = 1e-3,
    ) -> np.ndarray:
        """
        Inner optimization: minimize augmented Lagrangian via gradient descent + proximal.

            L_aug(W) = L(W) + λ||W||₁ + α*h(W) + (ρ/2)*h(W)²
        """
        W_new = W.copy()
        for _ in range(max_inner):
            loss, grad_loss = self._loss(W_new, X)
            h_val = self._h(W_new)
            grad_h = self._h_grad(W_new)

            # Total gradient (smooth part)
            grad = grad_loss + (alpha + rho * h_val) * grad_h

            # Gradient step
            W_new = W_new - lr * grad

            # Proximal step for L1 (soft thresholding)
            W_new = np.sign(W_new) * np.maximum(np.abs(W_new) - self.lambda1 * lr, 0)

            # Zero diagonal (no self-loops)
            np.fill_diagonal(W_new, 0)

        return W_new

    # ------------------------------------------------------------------
    # Main fit method
    # ------------------------------------------------------------------

    def fit(self, data: pd.DataFrame) -> DAG:
        """
        Learn DAG structure from data using NOTEARS.

        Parameters
        ----------
        data : pd.DataFrame
            Observational data. Each column is a variable.

        Returns
        -------
        DAG : Learned causal structure.
        """
        X = data.values.astype(float)
        n, d = X.shape

        # Standardize data
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        variables = list(data.columns)

        # Initialize W
        W = np.zeros((d, d))
        rho = 1.0
        alpha = 0.0

        for iteration in range(self.max_iter):
            # Inner optimization
            W_new = self._alm_step(W, X, rho, alpha)

            # Update Lagrange multiplier
            h_val = self._h(W_new)
            alpha += rho * h_val

            # Check convergence
            if abs(h_val) <= self.h_tol:
                W = W_new
                break

            # Increase penalty
            if abs(h_val) > 0.25 * abs(self._h(W)):
                rho = min(rho * 10, self.rho_max)

            W = W_new

            if rho >= self.rho_max:
                break

        # Threshold small weights
        W[np.abs(W) < self.threshold] = 0

        self.W_est_ = W

        # Build DAG from weight matrix
        dag = DAG(nodes=variables)
        for i, src in enumerate(variables):
            for j, tgt in enumerate(variables):
                if W[i, j] != 0:
                    try:
                        dag.add_edge(src, tgt)
                    except ValueError:
                        pass  # Skip cycles

        return dag

    @property
    def adjacency_matrix(self) -> Optional[np.ndarray]:
        """The estimated weighted adjacency matrix W."""
        return self.W_est_

    def adjacency_df(self, columns: List[str]) -> pd.DataFrame:
        """Return adjacency matrix as a labeled DataFrame."""
        if self.W_est_ is None:
            raise RuntimeError("Call fit() first.")
        return pd.DataFrame(self.W_est_, index=columns, columns=columns)
