"""
Structural Causal Models (SCMs).

An SCM is a 4-tuple M = <U, V, F, P(U)> where:
  U = exogenous (background) variables with distribution P(U)
  V = endogenous (observed) variables
  F = structural equations: each V_i = f_i(Pa(V_i), U_i)
  P(U) = joint distribution over exogenous noise

The SCM defines:
  1. An observational distribution P(V)
  2. Interventional distributions P(V | do(X=x)) via graph mutilation
  3. Counterfactual distributions via the 3-step AAP procedure

Reference: Pearl, J. (2000). Causality. Cambridge University Press.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from causality.core.dag import DAG


# ------------------------------------------------------------------
# Noise distributions
# ------------------------------------------------------------------

class NoiseDistribution:
    """Base class for exogenous noise distributions."""

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        raise NotImplementedError

    def log_prob(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class GaussianNoise(NoiseDistribution):
    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = mean
        self.std = std

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.normal(self.mean, self.std, size=n)

    def log_prob(self, u: np.ndarray) -> np.ndarray:
        from scipy.stats import norm
        return norm.logpdf(u, loc=self.mean, scale=self.std)


class UniformNoise(NoiseDistribution):
    def __init__(self, low: float = 0.0, high: float = 1.0):
        self.low = low
        self.high = high

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.uniform(self.low, self.high, size=n)

    def log_prob(self, u: np.ndarray) -> np.ndarray:
        from scipy.stats import uniform
        return uniform.logpdf(u, loc=self.low, scale=self.high - self.low)


class BernoulliNoise(NoiseDistribution):
    def __init__(self, p: float = 0.5):
        self.p = p

    def sample(self, n: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        return rng.binomial(1, self.p, size=n).astype(float)

    def log_prob(self, u: np.ndarray) -> np.ndarray:
        return np.where(u == 1, np.log(self.p), np.log(1 - self.p))


# ------------------------------------------------------------------
# Structural Equation
# ------------------------------------------------------------------

@dataclass
class StructuralEquation:
    """
    Represents a single structural equation: V_i = f_i(Pa(V_i), U_i)

    Parameters
    ----------
    variable : str
        The endogenous variable this equation defines.
    parents : list of str
        Direct causes (parent nodes in the DAG).
    function : callable
        f(parent_values: dict, noise: float) -> float
        Maps parent values + noise to the variable's value.
    noise_dist : NoiseDistribution
        Distribution of the exogenous noise term U_i.
    """

    variable: str
    parents: List[str]
    function: Callable[[Dict[str, float], float], float]
    noise_dist: NoiseDistribution = field(default_factory=GaussianNoise)

    def evaluate(self, parent_values: Dict[str, float], noise: float) -> float:
        return self.function(parent_values, noise)

    def sample_noise(self, n: int = 1, rng: Optional[np.random.Generator] = None) -> np.ndarray:
        return self.noise_dist.sample(n, rng)


# ------------------------------------------------------------------
# SCM
# ------------------------------------------------------------------

class SCM:
    """
    Structural Causal Model.

    Usage
    -----
    >>> eq_x = StructuralEquation("X", [], lambda pa, u: u, GaussianNoise())
    >>> eq_y = StructuralEquation("Y", ["X"], lambda pa, u: 2*pa["X"] + u, GaussianNoise(0, 0.1))
    >>> scm = SCM([eq_x, eq_y])
    >>> data = scm.sample(1000)
    >>> interventional = scm.do({"X": 3.0}).sample(1000)
    """

    def __init__(self, equations: List[StructuralEquation]):
        self._equations: Dict[str, StructuralEquation] = {eq.variable: eq for eq in equations}
        self._dag = self._build_dag()
        self._topo_order = self._dag.topological_order()

    # ------------------------------------------------------------------
    # DAG construction
    # ------------------------------------------------------------------

    def _build_dag(self) -> DAG:
        nodes = list(self._equations.keys())
        edges = []
        for var, eq in self._equations.items():
            for parent in eq.parents:
                edges.append((parent, var))
        return DAG(nodes, edges)

    @property
    def dag(self) -> DAG:
        return self._dag

    @property
    def variables(self) -> List[str]:
        return list(self._equations.keys())

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample(
        self,
        n: int = 1,
        noise_values: Optional[Dict[str, np.ndarray]] = None,
        rng: Optional[np.random.Generator] = None,
        return_noise: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Sample n observations from the observational distribution P(V).

        Parameters
        ----------
        n : int
            Number of samples.
        noise_values : dict, optional
            Pre-specified noise values {var: array}. Used in counterfactuals.
        rng : np.random.Generator, optional
        return_noise : bool
            If True, also return the sampled noise values.

        Returns
        -------
        dict mapping variable name -> np.ndarray of shape (n,)
        """
        rng = rng or np.random.default_rng()
        samples: Dict[str, np.ndarray] = {}
        noise_out: Dict[str, np.ndarray] = {}

        for var in self._topo_order:
            eq = self._equations[var]

            # Sample or use provided noise
            if noise_values and var in noise_values:
                u = np.atleast_1d(noise_values[var])
                if len(u) == 1:
                    u = np.repeat(u, n)
            else:
                u = eq.sample_noise(n, rng)

            noise_out[var] = u

            # Build parent value arrays
            parent_vals = {p: samples[p] for p in eq.parents}

            # Evaluate structural equation for each sample
            if parent_vals:
                result = np.array([
                    eq.evaluate({p: parent_vals[p][i] for p in eq.parents}, u[i])
                    for i in range(n)
                ])
            else:
                result = np.array([eq.evaluate({}, u[i]) for i in range(n)])

            samples[var] = result

        if return_noise:
            return samples, noise_out
        return samples

    # ------------------------------------------------------------------
    # Intervention: do(X = x)
    # ------------------------------------------------------------------

    def do(self, interventions: Dict[str, Any]) -> "SCM":
        """
        Return a new SCM with the intervention do(X=x) applied.

        Implements the graph mutilation:
          - Removes structural equations for intervened variables
          - Replaces them with constant equations (V_i = x_i)
          - Removes incoming edges (cuts from natural causes)

        Parameters
        ----------
        interventions : dict
            {variable: value} — hard interventions setting variables to constants.
        """
        new_equations = copy.deepcopy(list(self._equations.values()))

        for var, value in interventions.items():
            # Replace the equation with a constant (no parents, no noise)
            const_val = float(value)
            new_equations = [eq for eq in new_equations if eq.variable != var]
            new_equations.append(
                StructuralEquation(
                    variable=var,
                    parents=[],
                    function=lambda pa, u, v=const_val: v,
                    noise_dist=GaussianNoise(0, 0),  # zero noise
                )
            )

        return SCM(new_equations)

    def soft_do(self, variable: str, new_function: Callable, new_parents: List[str], noise_dist: Optional[NoiseDistribution] = None) -> "SCM":
        """
        Soft intervention: replace the structural equation without fixing the value.
        Useful for policy interventions (e.g., shifting the distribution).
        """
        new_equations = [eq for var, eq in self._equations.items() if var != variable]
        new_equations.append(
            StructuralEquation(
                variable=variable,
                parents=new_parents,
                function=new_function,
                noise_dist=noise_dist or self._equations[variable].noise_dist,
            )
        )
        return SCM(new_equations)

    # ------------------------------------------------------------------
    # Interventional distribution estimate
    # ------------------------------------------------------------------

    def interventional_mean(
        self,
        outcome: str,
        interventions: Dict[str, Any],
        n_samples: int = 10_000,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """
        Estimate E[outcome | do(interventions)] via Monte Carlo.
        """
        intervened_scm = self.do(interventions)
        samples = intervened_scm.sample(n_samples, rng=rng)
        return float(np.mean(samples[outcome]))

    def ate(
        self,
        treatment: str,
        outcome: str,
        treatment_val: float = 1.0,
        control_val: float = 0.0,
        n_samples: int = 10_000,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """
        Average Treatment Effect: E[Y|do(T=1)] - E[Y|do(T=0)].
        """
        e1 = self.interventional_mean(outcome, {treatment: treatment_val}, n_samples, rng)
        e0 = self.interventional_mean(outcome, {treatment: control_val}, n_samples, rng)
        return e1 - e0

    # ------------------------------------------------------------------
    # Abduction: infer noise from observed data
    # ------------------------------------------------------------------

    def abduct_noise(
        self,
        observations: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Abduction step (Step 1 of counterfactual reasoning).

        Given an observed context (unit-level data), infer the exogenous
        noise values U that are consistent with those observations.

        For deterministic/invertible SCMs, this is exact:
          U_i = V_i - f_i(Pa(V_i))

        For stochastic SCMs this is the posterior mode/mean.
        """
        noise = {}
        obs = dict(observations)

        for var in self._topo_order:
            if var not in obs:
                continue
            eq = self._equations[var]
            parent_vals = {p: obs[p] for p in eq.parents if p in obs}

            # Attempt to invert: U = V - f(Pa, 0)
            # Works for additive noise models f(pa, u) = g(pa) + u
            val_without_noise = eq.evaluate(parent_vals, 0.0)
            noise[var] = obs[var] - val_without_noise

        return noise

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def summary(self) -> str:
        lines = ["SCM Summary", "=" * 40]
        for var in self._topo_order:
            eq = self._equations[var]
            parents_str = ", ".join(eq.parents) if eq.parents else "{}"
            noise_type = type(eq.noise_dist).__name__
            lines.append(f"  {var} = f({parents_str}) + {noise_type}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"SCM(variables={self.variables})"
