"""
Instrumental Variables (IV) for causal inference under unmeasured confounding.

When there is unmeasured confounding between treatment T and outcome Y,
standard regression and propensity score methods are biased.
IV estimation uses an instrument Z that:

  1. Relevance:    Z affects T (Z is correlated with T)
  2. Exclusion:    Z affects Y only through T (Z has no direct effect on Y)
  3. Independence: Z is independent of unmeasured confounders U (Z ⊥ U)

Then: E[Y | do(T)] = E[Y | do(Z)] / E[T | do(Z)]  (for linear models)

This is the Local Average Treatment Effect (LATE) / Complier ATE.

Methods:
  - 2SLS: Two-Stage Least Squares (classical linear IV)
  - Wald estimator: Ratio estimator for binary Z, binary T
  - GMM: Generalized Method of Moments (robust to heteroskedasticity)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler


class InstrumentalVariables:
    """
    Instrumental Variable estimator for causal effects under unmeasured confounding.

    Parameters
    ----------
    method : str
        Estimation method: '2sls', 'wald', or 'gmm'.
    """

    def __init__(self, method: str = "2sls"):
        if method not in ("2sls", "wald", "gmm"):
            raise ValueError(f"Unknown method: {method}. Choose '2sls', 'wald', or 'gmm'.")
        self.method = method
        self._scaler = StandardScaler()

        self.first_stage_r2_: Optional[float] = None
        self.f_statistic_: Optional[float] = None
        self.late_: Optional[float] = None

    def fit_predict(
        self,
        data: pd.DataFrame,
        instrument: str,
        treatment: str,
        outcome: str,
        covariates: Optional[List[str]] = None,
        n_bootstrap: int = 200,
    ) -> Dict[str, float]:
        """
        Estimate LATE (Local Average Treatment Effect) using IV.

        Parameters
        ----------
        data : pd.DataFrame
        instrument : str
            Instrumental variable column.
        treatment : str
            Endogenous treatment column.
        outcome : str
            Outcome column.
        covariates : list of str, optional
            Additional exogenous covariates.
        n_bootstrap : int
            Bootstrap iterations for SE.

        Returns
        -------
        dict with 'late', 'se', 'ci_lower', 'ci_upper', 'f_statistic'
        """
        covariates = covariates or []
        late = self._estimate(data, instrument, treatment, outcome, covariates)
        self.late_ = late

        # Bootstrap SE
        boot_estimates = []
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            boot = data.sample(len(data), replace=True, random_state=rng.integers(1e6))
            try:
                boot_estimates.append(
                    self._estimate(boot, instrument, treatment, outcome, covariates)
                )
            except Exception:
                pass

        if boot_estimates:
            se = float(np.std(boot_estimates))
            ci_lower = float(np.percentile(boot_estimates, 2.5))
            ci_upper = float(np.percentile(boot_estimates, 97.5))
        else:
            se = ci_lower = ci_upper = float("nan")

        return {
            "late": late,
            "se": se,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "f_statistic": self.f_statistic_,
            "first_stage_r2": self.first_stage_r2_,
            "method": self.method,
        }

    def _estimate(
        self,
        data: pd.DataFrame,
        instrument: str,
        treatment: str,
        outcome: str,
        covariates: List[str],
    ) -> float:
        Z = data[instrument].values
        T = data[treatment].values
        Y = data[outcome].values

        if self.method == "wald":
            return self._wald(Z, T, Y)
        elif self.method == "2sls":
            return self._two_sls(Z, T, Y, covariates, data)
        elif self.method == "gmm":
            return self._gmm(Z, T, Y)

    # ------------------------------------------------------------------
    # Wald Estimator (binary Z, binary T)
    # ------------------------------------------------------------------

    def _wald(self, Z: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
        """
        Wald estimator:
            LATE = (E[Y|Z=1] - E[Y|Z=0]) / (E[T|Z=1] - E[T|Z=0])

        Valid for binary instrument and monotone compliance.
        """
        E_Y_Z1 = Y[Z == 1].mean()
        E_Y_Z0 = Y[Z == 0].mean()
        E_T_Z1 = T[Z == 1].mean()
        E_T_Z0 = T[Z == 0].mean()

        denominator = E_T_Z1 - E_T_Z0
        if abs(denominator) < 1e-8:
            raise ValueError(
                "Weak instrument: E[T|Z=1] ≈ E[T|Z=0]. "
                "The instrument has no effect on treatment."
            )

        return float((E_Y_Z1 - E_Y_Z0) / denominator)

    # ------------------------------------------------------------------
    # Two-Stage Least Squares (2SLS)
    # ------------------------------------------------------------------

    def _two_sls(
        self,
        Z: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        covariates: List[str],
        data: pd.DataFrame,
    ) -> float:
        """
        Two-Stage Least Squares:

        Stage 1: Regress T on Z (and covariates) → T̂
        Stage 2: Regress Y on T̂ (and covariates) → causal effect

        The coefficient on T̂ in Stage 2 is the IV estimate.
        """
        n = len(Z)

        # Build instrument matrix [Z, X, 1]
        if covariates and len(covariates) > 0:
            X = data[covariates].values
            Z_mat = np.column_stack([Z, X, np.ones(n)])
            T_mat = np.column_stack([T, X, np.ones(n)])  # For Stage 2
        else:
            Z_mat = np.column_stack([Z, np.ones(n)])
            T_mat = np.column_stack([T, np.ones(n)])

        # Stage 1: T ~ Z + X
        lr1 = LinearRegression(fit_intercept=False)
        lr1.fit(Z_mat, T)
        T_hat = lr1.predict(Z_mat)

        # First-stage statistics
        ss_res = np.sum((T - T_hat) ** 2)
        ss_tot = np.sum((T - T.mean()) ** 2)
        self.first_stage_r2_ = 1 - ss_res / (ss_tot + 1e-8)

        # F-statistic for instrument strength
        k = Z_mat.shape[1] - 1  # Number of instruments
        self.f_statistic_ = (self.first_stage_r2_ / k) / ((1 - self.first_stage_r2_) / (n - k - 1) + 1e-8)

        if self.f_statistic_ < 10:
            import warnings
            warnings.warn(
                f"Weak instrument detected (F={self.f_statistic_:.2f} < 10). "
                "IV estimates may be biased.",
                UserWarning,
            )

        # Stage 2: Y ~ T̂ + X
        if covariates and len(covariates) > 0:
            X = data[covariates].values
            T_hat_mat = np.column_stack([T_hat, X, np.ones(n)])
        else:
            T_hat_mat = np.column_stack([T_hat, np.ones(n)])

        lr2 = LinearRegression(fit_intercept=False)
        lr2.fit(T_hat_mat, Y)

        # Coefficient on T̂ is the causal effect
        return float(lr2.coef_[0])

    # ------------------------------------------------------------------
    # GMM
    # ------------------------------------------------------------------

    def _gmm(self, Z: np.ndarray, T: np.ndarray, Y: np.ndarray) -> float:
        """
        GMM estimator (just-identified case reduces to 2SLS).
        E[(Y - β*T) * Z] = 0  →  β = Cov(Y,Z) / Cov(T,Z)
        """
        cov_YZ = np.cov(Y, Z)[0, 1]
        cov_TZ = np.cov(T, Z)[0, 1]
        if abs(cov_TZ) < 1e-8:
            raise ValueError("Weak instrument: Cov(T, Z) ≈ 0.")
        return float(cov_YZ / cov_TZ)

    def check_relevance(
        self,
        data: pd.DataFrame,
        instrument: str,
        treatment: str,
        f_threshold: float = 10.0,
    ) -> Dict[str, Any]:
        """
        Check instrument relevance (first-stage F-statistic).

        Rule of thumb: F > 10 indicates strong instrument.
        """
        Z = data[instrument].values
        T = data[treatment].values
        n = len(Z)
        Z_mat = np.column_stack([Z, np.ones(n)])
        lr = LinearRegression(fit_intercept=False)
        lr.fit(Z_mat, T)
        T_hat = lr.predict(Z_mat)
        r2 = 1 - np.sum((T - T_hat) ** 2) / (np.sum((T - T.mean()) ** 2) + 1e-8)
        f_stat = (r2 / 1) / ((1 - r2) / (n - 2) + 1e-8)
        return {
            "f_statistic": f_stat,
            "r2_first_stage": r2,
            "strong_instrument": f_stat > f_threshold,
        }


# Fix missing import
from typing import Any
