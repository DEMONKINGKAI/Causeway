"""
Causal Effect Estimators.

Implements:
  - ATEEstimator: Average Treatment Effect
      E[Y(1) - Y(0)] = E[Y | do(T=1)] - E[Y | do(T=0)]

  - CATEEstimator: Conditional Average Treatment Effect
      τ(x) = E[Y(1) - Y(0) | X = x]

Methods:
  - IPW: Inverse Probability Weighting (propensity score weighting)
  - Regression Adjustment (G-computation / outcome regression)
  - Doubly Robust (DR) Estimator (combines IPW and regression)
  - Meta-learners: S-learner, T-learner, X-learner
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from causality.core.dag import DAG
from causality.core.do_calculus import DoCalculus


# ------------------------------------------------------------------
# ATE Estimator
# ------------------------------------------------------------------

class ATEEstimator:
    """
    Average Treatment Effect estimator.

    ATE = E[Y(1) - Y(0)] = E[Y | do(T=1)] - E[Y | do(T=0)]

    Supports multiple identification strategies:
      - 'regression': Outcome regression (G-formula)
      - 'ipw': Inverse Probability Weighting
      - 'doubly_robust': Doubly Robust (DR / AIPW)
      - 'backdoor': Backdoor adjustment via stratification

    Parameters
    ----------
    method : str
        Estimation method: 'regression', 'ipw', 'doubly_robust', or 'backdoor'.
    outcome_model : sklearn estimator, optional
        Model for E[Y | T, X]. Default: GradientBoostingRegressor.
    propensity_model : sklearn estimator, optional
        Model for P(T=1 | X). Default: LogisticRegression.
    dag : DAG, optional
        If provided, automatically finds adjustment set.
    """

    def __init__(
        self,
        method: str = "doubly_robust",
        outcome_model=None,
        propensity_model=None,
        dag: Optional[DAG] = None,
    ):
        if method not in ("regression", "ipw", "doubly_robust", "backdoor"):
            raise ValueError(f"Unknown method: {method}")
        self.method = method
        self.dag = dag
        self._outcome_model = outcome_model or GradientBoostingRegressor(n_estimators=100)
        self._propensity_model = propensity_model or LogisticRegression(max_iter=500)
        self._scaler = StandardScaler()

        self.ate_: Optional[float] = None
        self.ate_se_: Optional[float] = None

    def fit_predict(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: Optional[List[str]] = None,
        n_bootstrap: int = 200,
    ) -> Dict[str, float]:
        """
        Estimate ATE from data.

        Parameters
        ----------
        data : pd.DataFrame
        treatment : str
            Binary treatment column (0/1).
        outcome : str
            Continuous or binary outcome column.
        covariates : list of str, optional
            Adjustment covariates. If None and dag is provided, auto-selected.
        n_bootstrap : int
            Bootstrap iterations for SE estimation.

        Returns
        -------
        dict with 'ate', 'se', 'ci_lower', 'ci_upper'
        """
        if covariates is None and self.dag is not None:
            dc = DoCalculus(self.dag)
            adj_set = dc.find_backdoor_set(treatment, outcome)
            covariates = sorted(adj_set) if adj_set else []
        covariates = covariates or []

        ate = self._estimate(data, treatment, outcome, covariates)
        self.ate_ = ate

        # Bootstrap SE
        boot_ates = []
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            boot_data = data.sample(len(data), replace=True, random_state=rng.integers(1e6))
            try:
                boot_ates.append(self._estimate(boot_data, treatment, outcome, covariates))
            except Exception:
                pass

        if boot_ates:
            se = float(np.std(boot_ates))
            ci_lower = float(np.percentile(boot_ates, 2.5))
            ci_upper = float(np.percentile(boot_ates, 97.5))
        else:
            se = ci_lower = ci_upper = float("nan")

        self.ate_se_ = se

        return {
            "ate": ate,
            "se": se,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "method": self.method,
        }

    def _estimate(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: List[str],
    ) -> float:
        T = data[treatment].values
        Y = data[outcome].values

        if not covariates:
            return float(Y[T == 1].mean() - Y[T == 0].mean())

        X = self._scaler.fit_transform(data[covariates].values)

        if self.method == "regression":
            return self._regression(X, T, Y)
        elif self.method == "ipw":
            return self._ipw(X, T, Y)
        elif self.method == "doubly_robust":
            return self._doubly_robust(X, T, Y)
        elif self.method == "backdoor":
            return self._backdoor(data, treatment, outcome, covariates)

    # ------------------------------------------------------------------
    # Regression adjustment (G-formula)
    # ------------------------------------------------------------------

    def _regression(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
        """
        G-computation: fit E[Y | T, X], then marginalize over T.
            ATE = (1/n) Σ_i [μ(1, X_i) - μ(0, X_i)]
        """
        import copy
        XT = np.column_stack([T, X])
        m = copy.deepcopy(self._outcome_model)
        m.fit(XT, Y)

        mu1 = m.predict(np.column_stack([np.ones(len(X)), X]))
        mu0 = m.predict(np.column_stack([np.zeros(len(X)), X]))
        return float((mu1 - mu0).mean())

    # ------------------------------------------------------------------
    # IPW
    # ------------------------------------------------------------------

    def _ipw(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
        """
        Inverse Probability Weighting:
            ATE = E[T*Y/e(X)] - E[(1-T)*Y/(1-e(X))]
        where e(X) = P(T=1 | X).
        """
        import copy
        prop = copy.deepcopy(self._propensity_model)
        prop.fit(X, T)
        e = prop.predict_proba(X)[:, 1]
        e = np.clip(e, 0.01, 0.99)  # Stabilize

        ipw1 = np.mean(T * Y / e)
        ipw0 = np.mean((1 - T) * Y / (1 - e))
        return float(ipw1 - ipw0)

    # ------------------------------------------------------------------
    # Doubly Robust (AIPW)
    # ------------------------------------------------------------------

    def _doubly_robust(self, X: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
        """
        Augmented IPW (doubly robust):
            ATE = E[μ(1,X) - μ(0,X) + T*(Y-μ(1,X))/e(X) - (1-T)*(Y-μ(0,X))/(1-e(X))]

        Consistent if EITHER the outcome model OR propensity model is correctly specified.
        """
        import copy
        n = len(Y)
        XT = np.column_stack([T, X])

        # Outcome model (cross-fitted to reduce overfitting bias)
        outcome_m = copy.deepcopy(self._outcome_model)
        mu1_pred = cross_val_predict(outcome_m, np.column_stack([np.ones(n), X]), Y, cv=3)
        outcome_m2 = copy.deepcopy(self._outcome_model)
        mu0_pred = cross_val_predict(outcome_m2, np.column_stack([np.zeros(n), X]), Y, cv=3)

        # Propensity model (cross-fitted)
        prop = copy.deepcopy(self._propensity_model)
        e = cross_val_predict(prop, X, T, cv=3, method="predict_proba")[:, 1]
        e = np.clip(e, 0.01, 0.99)

        # DR estimator
        tau_i = (
            mu1_pred - mu0_pred
            + T * (Y - mu1_pred) / e
            - (1 - T) * (Y - mu0_pred) / (1 - e)
        )
        return float(tau_i.mean())

    def _backdoor(
        self, data: pd.DataFrame, treatment: str, outcome: str, covariates: List[str]
    ) -> float:
        if self.dag is None:
            raise ValueError("DAG required for backdoor method.")
        dc = DoCalculus(self.dag)
        return dc.backdoor_adjustment(data, treatment, outcome, set(covariates))


# ------------------------------------------------------------------
# CATE Estimator
# ------------------------------------------------------------------

class CATEEstimator:
    """
    Conditional Average Treatment Effect estimator.

    τ(x) = E[Y(1) - Y(0) | X = x]

    Implements meta-learners:
      - T-learner: Fit separate outcome models for T=0 and T=1.
      - S-learner: Fit one model including T as a feature.
      - X-learner: Cross-fitting for improved performance.

    Parameters
    ----------
    learner : str
        Meta-learner type: 'T', 'S', or 'X'.
    base_model : sklearn estimator, optional
        Base regression model. Default: GradientBoostingRegressor.
    """

    def __init__(
        self,
        learner: str = "T",
        base_model=None,
        propensity_model=None,
    ):
        if learner not in ("T", "S", "X"):
            raise ValueError(f"Unknown learner: {learner}. Choose 'T', 'S', or 'X'.")
        self.learner = learner
        self._base_model = base_model or GradientBoostingRegressor(n_estimators=100)
        self._prop_model = propensity_model or RandomForestClassifier(n_estimators=100)
        self._scaler = StandardScaler()

        self._mu0 = None
        self._mu1 = None
        self._cate_model = None

    def fit(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: List[str],
    ) -> "CATEEstimator":
        """Fit the CATE model."""
        import copy

        T = data[treatment].values
        Y = data[outcome].values
        X = self._scaler.fit_transform(data[covariates].values)

        if self.learner == "T":
            self._mu0 = copy.deepcopy(self._base_model)
            self._mu1 = copy.deepcopy(self._base_model)
            self._mu0.fit(X[T == 0], Y[T == 0])
            self._mu1.fit(X[T == 1], Y[T == 1])

        elif self.learner == "S":
            XT = np.column_stack([T, X])
            self._mu0 = copy.deepcopy(self._base_model)
            self._mu0.fit(XT, Y)

        elif self.learner == "X":
            # Stage 1: T-learner models
            self._mu0 = copy.deepcopy(self._base_model)
            self._mu1 = copy.deepcopy(self._base_model)
            self._mu0.fit(X[T == 0], Y[T == 0])
            self._mu1.fit(X[T == 1], Y[T == 1])

            # Stage 2: Imputed treatment effects
            tau1 = Y[T == 1] - self._mu0.predict(X[T == 1])  # Treated units
            tau0 = self._mu1.predict(X[T == 0]) - Y[T == 0]  # Control units

            # Stage 3: CATE model
            import copy
            self._cate_model_0 = copy.deepcopy(self._base_model)
            self._cate_model_1 = copy.deepcopy(self._base_model)
            self._cate_model_0.fit(X[T == 0], tau0)
            self._cate_model_1.fit(X[T == 1], tau1)

            # Propensity for weighting
            self._prop = copy.deepcopy(self._prop_model)
            self._prop.fit(X, T)

        return self

    def predict(self, X_new: pd.DataFrame, covariates: List[str]) -> np.ndarray:
        """
        Predict individual treatment effects τ(x) for new observations.

        Parameters
        ----------
        X_new : pd.DataFrame
        covariates : list of str

        Returns
        -------
        np.ndarray of CATE estimates, one per row.
        """
        X = self._scaler.transform(X_new[covariates].values)

        if self.learner == "T":
            return self._mu1.predict(X) - self._mu0.predict(X)

        elif self.learner == "S":
            mu1 = self._mu0.predict(np.column_stack([np.ones(len(X)), X]))
            mu0 = self._mu0.predict(np.column_stack([np.zeros(len(X)), X]))
            return mu1 - mu0

        elif self.learner == "X":
            e = self._prop.predict_proba(X)[:, 1]
            e = np.clip(e, 0.01, 0.99)
            tau0 = self._cate_model_0.predict(X)
            tau1 = self._cate_model_1.predict(X)
            # Weight by propensity score
            return e * tau0 + (1 - e) * tau1

    def ate(self, X_new: pd.DataFrame, covariates: List[str]) -> float:
        """Marginal ATE from CATE predictions."""
        return float(self.predict(X_new, covariates).mean())
