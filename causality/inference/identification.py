"""
Causal Identification.

Determines when and how a causal effect P(Y | do(X)) can be computed from
purely observational data P(V), given a causal graph G.

Implements:
  - Backdoor criterion (Pearl, 1993)
  - Frontdoor criterion (Pearl, 1995)
  - ID algorithm — simplified (Shpitser & Pearl, 2006)
  - C-component factorization for non-parametric identification
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from causality.core.dag import DAG
from causality.core.do_calculus import DoCalculus, IdentificationResult


class CausalIdentification:
    """
    High-level interface for causal identification.

    Given a DAG and a treatment-outcome pair, determines:
    1. Whether the causal effect is identifiable.
    2. What adjustment strategy to use.
    3. The identifying formula.

    Parameters
    ----------
    dag : DAG
        The causal graph (may include hidden/latent variables).
    observed : set of str, optional
        Set of observed variables. If None, all variables are assumed observed.
    """

    def __init__(self, dag: DAG, observed: Optional[Set[str]] = None):
        self.dag = dag
        self.observed = observed or set(dag.nodes)
        self._do_calc = DoCalculus(dag)

    def identify(self, treatment: str, outcome: str) -> IdentificationResult:
        """
        Identify the causal effect of treatment on outcome.

        Tries identification strategies in order:
          1. No confounding (direct identification)
          2. Backdoor adjustment
          3. Frontdoor adjustment

        Returns
        -------
        IdentificationResult with method, adjustment set, and formula.
        """
        return self._do_calc.identify(treatment, outcome)

    def identify_multiple(self, treatments: Set[str], outcome: str) -> Dict[str, IdentificationResult]:
        """Identify causal effects for each treatment on the outcome."""
        return {t: self.identify(t, outcome) for t in treatments}

    def minimal_adjustment_set(self, treatment: str, outcome: str) -> Optional[Set[str]]:
        """
        Find the minimal valid adjustment set (O-set / minimal backdoor set).

        Prefers empty set if valid, then parents, then other sets.
        """
        result = self.identify(treatment, outcome)
        return result.adjustment_set

    def all_valid_adjustment_sets(
        self, treatment: str, outcome: str, max_size: Optional[int] = None
    ) -> List[Set[str]]:
        """
        Enumerate all valid backdoor adjustment sets.

        Parameters
        ----------
        max_size : int, optional
            Maximum set size to consider.
        """
        import itertools

        candidates = set(self.dag.nodes) - {treatment, outcome}
        t_descendants = self.dag.descendants(treatment)
        # Cannot adjust on descendants of treatment
        candidates -= t_descendants

        valid_sets = []
        max_size = max_size or len(candidates)

        for size in range(min(max_size, len(candidates)) + 1):
            for subset in itertools.combinations(sorted(candidates), size):
                s = set(subset)
                if self._do_calc.satisfies_backdoor(s, treatment, outcome):
                    valid_sets.append(s)

        return valid_sets

    def is_identifiable(self, treatment: str, outcome: str) -> bool:
        return self.identify(treatment, outcome).identified

    def __repr__(self) -> str:
        return f"CausalIdentification(dag={self.dag}, observed={self.observed})"
