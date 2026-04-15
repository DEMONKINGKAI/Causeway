"""
SCMLearner — fits structural equations directly from data.

Given a discovered (or manually specified) DAG and a DataFrame, this module
estimates every structural equation

    V_i = f_i(Pa(V_i), U_i)

from the observed data so that *nothing is hard-coded*.

Algorithm per node
------------------
Let Pa = parents of V_i in the DAG, y = V_i column.

1.  **Root node** (no parents):
        V_i ~ N(mean(y), std(y))     [or Bernoulli if binary]
        f(pa, u) = u

2.  **Continuous child** (unique values > 10):
        Fit OLS: y = Xβ + ε
        f(pa, u) = intercept + Σ β_j · pa_j + u
        ε ~ N(0, std(residuals))

3.  **Binary child** (only 0/1 values):
        Fit logistic regression: P(y=1 | X) = σ(Xβ)
        f(pa, u) = 1{σ(intercept + Σ β_j·pa_j) > u}
        u ~ Uniform(0, 1)            [threshold noise]

Each fitted StructuralEquation carries a ``meta`` dict with:
    - type          : "root_continuous" | "root_binary" | "linear" | "logistic"
    - equation_str  : human-readable equation string (shown in node inspector)
    - coefficients  : {parent: coef} mapping
    - intercept     : float
    - r2            : R² (OLS) or pseudo-R² (logistic)
    - noise_std     : residual std (continuous) or None (binary)
    - n_samples     : training sample count
"""

from __future__ import annotations

import copy
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from causality.core.dag import DAG
from causality.core.scm import (
    GaussianNoise,
    UniformNoise,
    BernoulliNoise,
    StructuralEquation,
    SCM,
)


# ------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------

def _is_binary(series: pd.Series) -> bool:
    vals = series.dropna().unique()
    return set(vals).issubset({0, 1, 0.0, 1.0, True, False})


def _format_equation(variable: str, parents: List[str],
                     coef: np.ndarray, intercept: float,
                     eq_type: str) -> str:
    """Build a pretty equation string like  Y = 0.45·X + 0.32·Z + 1.21"""
    if eq_type in ("root_continuous", "root_binary"):
        return f"{variable}  ~  data distribution"

    terms = []
    for p, c in zip(parents, coef):
        sign = "+" if c >= 0 else "-"
        terms.append(f"{sign} {abs(c):.3f}*{p}")

    # intercept
    sign = "+" if intercept >= 0 else "-"
    terms.append(f"{sign} {abs(intercept):.3f}")

    rhs = "  ".join(terms).lstrip("+ ").strip()
    if eq_type == "logistic":
        return f"{variable}  =  sigmoid( {rhs} )  > U"
    return f"{variable}  =  {rhs}  +  e"


# ------------------------------------------------------------------
# SCMLearner
# ------------------------------------------------------------------

class SCMLearner:
    """
    Fit a full SCM from a DAG and a DataFrame.

    Parameters
    ----------
    standardize : bool
        If True, standardize continuous predictors before fitting (improves
        numerical stability; coefficients are reported on original scale).
    min_samples : int
        Minimum number of complete-case rows required to fit a node; nodes
        with fewer rows are skipped.

    Example
    -------
    >>> learner = SCMLearner()
    >>> scm = learner.fit(dag, df)
    >>> print(learner.summary())
    """

    def __init__(self, standardize: bool = True, min_samples: int = 30):
        self.standardize = standardize
        self.min_samples = min_samples
        self._fit_results: Dict[str, dict] = {}   # node → meta dict

    # ------------------------------------------------------------------
    # public
    # ------------------------------------------------------------------

    def fit(self, dag: DAG, data: pd.DataFrame) -> SCM:
        """
        Fit structural equations for every node present in *both* the DAG
        and the DataFrame.  Returns a ready-to-use SCM.
        """
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.metrics import r2_score

        self._fit_results = {}
        equations: List[StructuralEquation] = []

        # Only fit nodes that appear in the data
        available = set(data.columns)
        order = [n for n in dag.topological_order() if n in available]

        for node in order:
            parents = [p for p in dag.parents(node) if p in available]
            y_raw = data[node]

            # ── drop rows with any NaN in node or its parents ──────────
            cols = [node] + parents
            subset = data[cols].dropna()
            n = len(subset)

            if n < self.min_samples:
                warnings.warn(
                    f"SCMLearner: node '{node}' has only {n} complete rows "
                    f"(min={self.min_samples}); skipping.",
                    UserWarning,
                )
                continue

            y = subset[node].values.astype(float)
            binary = _is_binary(subset[node])

            # ── ROOT NODE ───────────────────────────────────────────────
            if not parents:
                if binary:
                    p_val = float(y.mean())
                    eq_type = "root_binary"
                    noise   = BernoulliNoise(p_val)
                    fn      = _make_root_fn()
                    meta    = dict(
                        type="root_binary",
                        equation_str=f"{node}  ~  Bernoulli({p_val:.3f})",
                        coefficients={},
                        intercept=p_val,
                        r2=None,
                        noise_std=None,
                        n_samples=n,
                    )
                else:
                    mu  = float(y.mean())
                    std = float(y.std()) or 1.0
                    eq_type = "root_continuous"
                    noise   = GaussianNoise(mu, std)
                    fn      = _make_root_fn()
                    meta    = dict(
                        type="root_continuous",
                        equation_str=f"{node}  ~  N({mu:.3f},  {std:.3f}^2)",
                        coefficients={},
                        intercept=mu,
                        r2=None,
                        noise_std=std,
                        n_samples=n,
                    )

            # ── CHILD NODE ──────────────────────────────────────────────
            else:
                X_raw = subset[parents].values.astype(float)

                if self.standardize:
                    x_mean = X_raw.mean(axis=0)
                    x_std  = X_raw.std(axis=0)
                    x_std[x_std == 0] = 1.0
                    X_fit  = (X_raw - x_mean) / x_std
                else:
                    x_mean = np.zeros(X_raw.shape[1])
                    x_std  = np.ones(X_raw.shape[1])
                    X_fit  = X_raw

                # ── BINARY child: logistic regression ──
                if binary:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        lr = LogisticRegression(max_iter=500, solver="lbfgs")
                        lr.fit(X_fit, y.astype(int))

                    # Back-transform coefficients to original scale
                    coef_orig = lr.coef_[0] / x_std
                    intcpt    = float(lr.intercept_[0]) - float(coef_orig @ x_mean)
                    y_pred    = lr.predict(X_fit)
                    acc       = float((y_pred == y.astype(int)).mean())

                    # Pseudo-R² (McFadden)
                    from sklearn.metrics import log_loss
                    ll_model = -log_loss(y.astype(int), lr.predict_proba(X_fit),
                                         normalize=False)
                    p_base   = y.mean()
                    ll_null  = n * (p_base * np.log(p_base + 1e-12) +
                                    (1-p_base) * np.log(1-p_base + 1e-12))
                    pseudo_r2 = float(1 - ll_model / (ll_null + 1e-12))
                    pseudo_r2 = max(0.0, min(1.0, pseudo_r2))

                    eq_str = _format_equation(node, parents, coef_orig, intcpt, "logistic")
                    fn     = _make_logistic_fn(parents, coef_orig, intcpt)
                    noise  = UniformNoise(0.0, 1.0)

                    meta = dict(
                        type="logistic",
                        equation_str=eq_str,
                        coefficients=dict(zip(parents, coef_orig.tolist())),
                        intercept=intcpt,
                        r2=pseudo_r2,
                        noise_std=None,
                        accuracy=acc,
                        n_samples=n,
                    )

                # ── CONTINUOUS child: OLS ──
                else:
                    lr = LinearRegression()
                    lr.fit(X_fit, y)

                    coef_orig = lr.coef_ / x_std
                    intcpt    = float(lr.intercept_) - float(coef_orig @ x_mean)

                    residuals = y - (X_raw @ coef_orig + intcpt)
                    noise_std = float(residuals.std()) or 0.01
                    r2        = float(r2_score(y, lr.predict(X_fit)))
                    r2        = max(0.0, min(1.0, r2))

                    eq_str = _format_equation(node, parents, coef_orig, intcpt, "linear")
                    fn     = _make_linear_fn(parents, coef_orig, intcpt)
                    noise  = GaussianNoise(0.0, noise_std)

                    meta = dict(
                        type="linear",
                        equation_str=eq_str,
                        coefficients=dict(zip(parents, coef_orig.tolist())),
                        intercept=intcpt,
                        r2=r2,
                        noise_std=noise_std,
                        n_samples=n,
                    )

            eq = StructuralEquation(
                variable=node,
                parents=parents,
                function=fn,
                noise_dist=noise,
            )
            eq.meta = meta          # attach metadata for display
            equations.append(eq)
            self._fit_results[node] = meta

        if not equations:
            raise ValueError("SCMLearner: no nodes could be fitted (check column names).")

        return SCM(equations)

    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Print a table of fitted equations."""
        if not self._fit_results:
            return "SCMLearner: not fitted yet."
        lines = ["=" * 72, f"{'SCM Fitted Equations':^72}", "=" * 72]
        for node, m in self._fit_results.items():
            lines.append(f"\n  {m['equation_str']}")
            if m["r2"] is not None:
                lines.append(f"    R² = {m['r2']:.4f}   n = {m['n_samples']}")
            else:
                lines.append(f"    n = {m['n_samples']}")
        lines.append("=" * 72)
        return "\n".join(lines)

    def get_meta(self, node: str) -> Optional[dict]:
        return self._fit_results.get(node)

    def all_meta(self) -> Dict[str, dict]:
        return dict(self._fit_results)


# ------------------------------------------------------------------
# Closure factories  (avoid late-binding bugs in Python loops)
# ------------------------------------------------------------------

def _make_root_fn():
    """Root node: value = noise sample."""
    def fn(pa: dict, u: float) -> float:
        return float(u)
    return fn


def _make_linear_fn(parents: List[str], coef: np.ndarray, intercept: float):
    """Linear structural equation: V = intercept + Σ coef_j * Pa_j + U"""
    _coef      = np.array(coef, dtype=float)
    _intercept = float(intercept)
    _parents   = list(parents)

    def fn(pa: dict, u: float) -> float:
        x = np.array([pa[p] for p in _parents], dtype=float)
        return float(_intercept + _coef @ x + u)
    return fn


def _make_logistic_fn(parents: List[str], coef: np.ndarray, intercept: float):
    """
    Binary structural equation:
        P(V=1 | Pa) = sigmoid(intercept + Σ coef_j * Pa_j)
        V = 1  if  P(V=1 | Pa) > U,  U ~ Uniform(0,1)
    """
    _coef      = np.array(coef, dtype=float)
    _intercept = float(intercept)
    _parents   = list(parents)

    def fn(pa: dict, u: float) -> float:
        x     = np.array([pa[p] for p in _parents], dtype=float)
        logit = _intercept + float(_coef @ x)
        prob  = 1.0 / (1.0 + np.exp(-logit))
        return float(prob > u)
    return fn
