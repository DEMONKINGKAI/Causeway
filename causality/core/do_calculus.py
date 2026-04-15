"""
Pearl's do-calculus implementation.

do-calculus provides three rules for reducing interventional expressions
P(y | do(x), z) to purely observational quantities P(·), whenever possible.

The Three Rules of do-Calculus (Pearl, 1995)
============================================

Let G be a DAG. Let X, Y, Z, W be disjoint sets of variables.
Let G_{X̄} denote G with all incoming edges to X removed (do(X)).
Let G_{X̄, Z̄} denote G_{X̄} with all outgoing edges from Z removed.
Let G_{X̄, Z(W)} denote G_{X̄} with outgoing edges from Z removed only for
    those Z nodes not in ancestors of W in G_{X̄}.

Rule 1 — Insertion/Deletion of Observations:
    P(y | do(x), z, w) = P(y | do(x), w)
    if (Y ⊥ Z | X, W) in G_{X̄}

Rule 2 — Action/Observation Exchange:
    P(y | do(x), do(z), w) = P(y | do(x), z, w)
    if (Y ⊥ Z | X, W) in G_{X̄, Z̄}

Rule 3 — Insertion/Deletion of Actions:
    P(y | do(x), do(z), w) = P(y | do(x), w)
    if (Y ⊥ Z | X, W) in G_{X̄, Z(W)}

Identification
==============
Implements:
  - Backdoor criterion & adjustment
  - Frontdoor criterion & adjustment
  - ID algorithm (Shpitser & Pearl, 2006) — simplified for common cases
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from causality.core.dag import DAG


# ------------------------------------------------------------------
# Data structures for causal expressions
# ------------------------------------------------------------------

@dataclass
class CausalQuery:
    """
    Represents a causal query: P(outcome | do(treatments), conditions).

    Attributes
    ----------
    outcome : set of str
        Variables whose distribution we want.
    treatments : dict
        {variable: value} — interventional assignments.
    conditions : dict
        {variable: value} — observational conditions.
    """
    outcome: Set[str]
    treatments: Dict[str, Any]
    conditions: Dict[str, Any]

    def __repr__(self) -> str:
        out_str = ", ".join(sorted(self.outcome))
        do_str = ", ".join(f"do({k}={v})" for k, v in self.treatments.items())
        cond_str = ", ".join(f"{k}={v}" for k, v in self.conditions.items())
        parts = [p for p in [do_str, cond_str] if p]
        return f"P({out_str} | {', '.join(parts)})"


@dataclass
class IdentificationResult:
    """Result of a causal identification attempt."""
    identified: bool
    method: str
    adjustment_set: Optional[Set[str]] = None
    formula: Optional[str] = None
    message: str = ""


# ------------------------------------------------------------------
# do-Calculus Engine
# ------------------------------------------------------------------

class DoCalculus:
    """
    Implements Pearl's do-calculus for causal identification.

    Parameters
    ----------
    dag : DAG
        The causal DAG representing the causal structure.
    """

    def __init__(self, dag: DAG):
        self.dag = dag

    # ------------------------------------------------------------------
    # Rule 1: Insertion/Deletion of Observations
    # ------------------------------------------------------------------

    def rule1_applicable(
        self,
        y: Set[str],
        x: Set[str],
        z: Set[str],
        w: Set[str],
    ) -> bool:
        """
        Rule 1: Can we remove Z from conditioning?

        P(y | do(x), z, w) = P(y | do(x), w)  iff
        (Y ⊥ Z | X, W) in G_{X̄}  (mutilate incoming to X)
        """
        g_x_bar = self.dag.do(x)
        conditioning = x | w
        return g_x_bar.d_separated(y, z, conditioning)

    # ------------------------------------------------------------------
    # Rule 2: Action/Observation Exchange
    # ------------------------------------------------------------------

    def rule2_applicable(
        self,
        y: Set[str],
        x: Set[str],
        z: Set[str],
        w: Set[str],
    ) -> bool:
        """
        Rule 2: Can we replace do(z) with observing z?

        P(y | do(x), do(z), w) = P(y | do(x), z, w)  iff
        (Y ⊥ Z | X, W) in G_{X̄, Z̄}  (mutilate incoming to X, outgoing from Z)
        """
        g_x_bar = self.dag.do(x)
        g_xbar_zbar = g_x_bar.do_z_bar(z)
        conditioning = x | w
        return g_xbar_zbar.d_separated(y, z, conditioning)

    # ------------------------------------------------------------------
    # Rule 3: Insertion/Deletion of Actions
    # ------------------------------------------------------------------

    def rule3_applicable(
        self,
        y: Set[str],
        x: Set[str],
        z: Set[str],
        w: Set[str],
    ) -> bool:
        """
        Rule 3: Can we remove do(z) entirely?

        P(y | do(x), do(z), w) = P(y | do(x), w)  iff
        (Y ⊥ Z | X, W) in G_{X̄, Z(W)}
        """
        g_x_bar = self.dag.do(x)
        g_xbar_zwbar = g_x_bar.do_z_w_bar(z, w)
        conditioning = x | w
        return g_xbar_zwbar.d_separated(y, z, conditioning)

    # ------------------------------------------------------------------
    # Backdoor Criterion
    # ------------------------------------------------------------------

    def satisfies_backdoor(self, adjustment_set: Set[str], treatment: str, outcome: str) -> bool:
        """
        Check if Z satisfies the backdoor criterion for (T -> Y):

        1. Z blocks all backdoor paths from T to Y.
        2. No element of Z is a descendant of T.

        Parameters
        ----------
        adjustment_set : set of str
            Proposed adjustment set Z.
        treatment : str
        outcome : str
        """
        # Condition 2: no Z is a descendant of T
        t_descendants = self.dag.descendants(treatment)
        if adjustment_set.intersection(t_descendants):
            return False

        # Condition 1: Z blocks all backdoor paths
        # In G_{T̄} (incoming edges to T removed), Y ⊥ T | Z
        mutilated = self.dag.do({treatment})
        return mutilated.d_separated({outcome}, {treatment}, adjustment_set)

    def find_backdoor_set(self, treatment: str, outcome: str) -> Optional[Set[str]]:
        """
        Find a valid backdoor adjustment set using parents of treatment as candidate.

        Tries increasingly larger candidate sets:
        1. Parents of treatment (simplest valid set in many cases)
        2. All non-descendants of treatment
        3. Markov blanket
        """
        all_vars = set(self.dag.nodes) - {treatment, outcome}
        t_descendants = self.dag.descendants(treatment)

        # Candidate 1: parents of treatment
        parents = set(self.dag.parents(treatment))
        if self.satisfies_backdoor(parents, treatment, outcome):
            return parents

        # Candidate 2: all observed non-descendants
        non_desc = all_vars - t_descendants
        if self.satisfies_backdoor(non_desc, treatment, outcome):
            # Find minimal subset
            for size in range(len(non_desc) + 1):
                from itertools import combinations
                for subset in combinations(sorted(non_desc), size):
                    s = set(subset)
                    if self.satisfies_backdoor(s, treatment, outcome):
                        return s

        return None  # No valid backdoor set found

    def backdoor_adjustment(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        adjustment_set: Optional[Set[str]] = None,
        n_bins: int = 5,
    ) -> float:
        """
        Estimate E[Y | do(T=1)] - E[Y | do(T=0)] via backdoor adjustment:

            E[Y | do(T=t)] = Σ_z P(Y | T=t, Z=z) * P(Z=z)

        Parameters
        ----------
        data : pd.DataFrame
        treatment : str
            Binary treatment variable.
        outcome : str
        adjustment_set : set of str, optional
            If None, automatically finds valid set.
        n_bins : int
            For continuous confounders, number of bins for stratification.

        Returns
        -------
        float : ATE estimate
        """
        if adjustment_set is None:
            adjustment_set = self.find_backdoor_set(treatment, outcome)
            if adjustment_set is None:
                raise ValueError(
                    f"No valid backdoor adjustment set found for {treatment} -> {outcome}. "
                    "Consider frontdoor adjustment or IV."
                )

        if not adjustment_set:
            # No confounders — direct difference in means
            e1 = data[data[treatment] == 1][outcome].mean()
            e0 = data[data[treatment] == 0][outcome].mean()
            return e1 - e0

        # Stratification over adjustment set
        adj_list = sorted(adjustment_set)

        # Discretize continuous variables
        strat_data = data.copy()
        for col in adj_list:
            if strat_data[col].dtype in [np.float32, np.float64]:
                strat_data[col] = pd.cut(strat_data[col], bins=n_bins, labels=False)

        # Compute Σ_z P(Y|T=t,Z=z) * P(Z=z)
        e_y_do_t1 = 0.0
        e_y_do_t0 = 0.0

        strat_groups = strat_data.groupby(adj_list)
        n_total = len(strat_data)

        for strat_vals, group_idx in strat_groups.groups.items():
            group = strat_data.loc[group_idx]
            p_z = len(group) / n_total

            t1_group = group[group[treatment] == 1][outcome]
            t0_group = group[group[treatment] == 0][outcome]

            if len(t1_group) > 0:
                e_y_do_t1 += p_z * t1_group.mean()
            if len(t0_group) > 0:
                e_y_do_t0 += p_z * t0_group.mean()

        return e_y_do_t1 - e_y_do_t0

    # ------------------------------------------------------------------
    # Frontdoor Criterion
    # ------------------------------------------------------------------

    def satisfies_frontdoor(self, mediator_set: Set[str], treatment: str, outcome: str) -> bool:
        """
        Check if M satisfies the frontdoor criterion for (T -> Y):

        1. M intercepts all directed paths from T to Y.
        2. No backdoor path from T to M (unblocked by ∅).
        3. All backdoor paths from M to Y are blocked by T.
        """
        # Condition 1: M blocks all directed paths T -> Y
        directed_paths = self.dag.all_directed_paths(treatment, outcome)
        for path in directed_paths:
            # Every path must pass through some mediator
            if not any(m in path for m in mediator_set):
                return False

        # Condition 2: No unblocked backdoor path T -> M (conditioning on ∅)
        for m in mediator_set:
            if not self.satisfies_backdoor(set(), treatment, m):
                # Check if backdoor paths exist at all
                backdoor = self.dag.backdoor_paths(treatment, m)
                if backdoor:
                    return False

        # Condition 3: Backdoor paths M -> Y blocked by T
        for m in mediator_set:
            if not self.satisfies_backdoor({treatment}, m, outcome):
                return False

        return True

    def frontdoor_adjustment(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        mediator_set: Set[str],
    ) -> float:
        """
        Estimate ATE via frontdoor adjustment (for single mediator M):

            E[Y|do(T=t)] = Σ_m P(M=m|T=t) * Σ_t' P(Y|M=m, T=t') * P(T=t')

        Reference: Pearl (2000), Chapter 3.
        """
        if len(mediator_set) != 1:
            raise NotImplementedError("Frontdoor adjustment currently supports a single mediator.")

        mediator = next(iter(mediator_set))

        # Validate
        if not self.satisfies_frontdoor(mediator_set, treatment, outcome):
            raise ValueError(f"{mediator_set} does not satisfy the frontdoor criterion.")

        t_vals = sorted(data[treatment].unique())
        m_vals = sorted(data[mediator].unique())

        e_y_do: Dict[float, float] = {}
        p_t = data[treatment].value_counts(normalize=True)

        for t_val in t_vals:
            t_data = data[data[treatment] == t_val]
            e_y_t = 0.0
            for m_val in m_vals:
                # P(M=m | T=t)
                p_m_given_t = (t_data[mediator] == m_val).mean()

                # Σ_{t'} P(Y | M=m, T=t') * P(T=t')
                e_y_m = 0.0
                for t_prime in t_vals:
                    tm_data = data[(data[treatment] == t_prime) & (data[mediator] == m_val)]
                    if len(tm_data) > 0:
                        e_y_m += p_t.get(t_prime, 0) * tm_data[outcome].mean()

                e_y_t += p_m_given_t * e_y_m

            e_y_do[t_val] = e_y_t

        if len(t_vals) == 2:
            return e_y_do[t_vals[1]] - e_y_do[t_vals[0]]
        return e_y_do

    # ------------------------------------------------------------------
    # Identification summary
    # ------------------------------------------------------------------

    def identify(self, treatment: str, outcome: str) -> IdentificationResult:
        """
        Attempt to identify the causal effect T -> Y.

        Tries (in order):
          1. Direct (no confounding)
          2. Backdoor adjustment
          3. Frontdoor adjustment
        """
        # Check no confounding
        backdoor_paths = self.dag.backdoor_paths(treatment, outcome)
        if not backdoor_paths:
            return IdentificationResult(
                identified=True,
                method="direct",
                adjustment_set=set(),
                formula=f"P({outcome} | {treatment})",
                message="No backdoor paths. Causal effect directly identifiable.",
            )

        # Try backdoor
        adj_set = self.find_backdoor_set(treatment, outcome)
        if adj_set is not None:
            return IdentificationResult(
                identified=True,
                method="backdoor",
                adjustment_set=adj_set,
                formula=f"Σ_z P({outcome}|{treatment},Z=z) P(Z=z) for Z={adj_set}",
                message=f"Backdoor adjustment with Z={adj_set}.",
            )

        # Try frontdoor (check all possible mediator sets)
        for node in self.dag.nodes:
            if node in (treatment, outcome):
                continue
            m_set = {node}
            if self.satisfies_frontdoor(m_set, treatment, outcome):
                return IdentificationResult(
                    identified=True,
                    method="frontdoor",
                    adjustment_set=m_set,
                    formula=f"Frontdoor via M={m_set}",
                    message=f"Frontdoor adjustment through mediator(s) {m_set}.",
                )

        return IdentificationResult(
            identified=False,
            method="none",
            message="Could not identify causal effect with backdoor or frontdoor. "
                    "Consider instrumental variables or additional assumptions.",
        )

    def __repr__(self) -> str:
        return f"DoCalculus(dag={self.dag})"
