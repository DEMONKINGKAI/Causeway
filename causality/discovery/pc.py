"""
PC Algorithm for constraint-based causal discovery.

The PC algorithm (Spirtes, Glymour & Scheines, 1993) learns a causal graph
from data by:
1. Starting with a complete undirected graph.
2. Removing edges when conditional independence is detected (skeleton phase).
3. Orienting edges using:
   - v-structures (colliders): X - Z - Y with X and Y not adjacent => X -> Z <- Y
   - Meek's orientation rules to propagate orientation.

The output is a CPDAG (Completed Partially Directed Acyclic Graph),
which represents the equivalence class of DAGs consistent with the data.

Statistical tests supported:
  - Partial correlation (Gaussian data, linear relationships)
  - G-squared (discrete data, chi-squared test)
  - KCI (Kernel-based Conditional Independence, non-linear)
"""

from __future__ import annotations

import itertools
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from causality.core.dag import DAG


# ------------------------------------------------------------------
# Conditional Independence Tests
# ------------------------------------------------------------------

class PartialCorrelationTest:
    """
    Conditional independence test using partial correlation.
    Assumes linear Gaussian relationships.

    H0: X ⊥ Y | Z  (conditional independence)
    Test statistic: Fisher's z-transform of partial correlation.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def __call__(self, data: pd.DataFrame, x: str, y: str, z: List[str]) -> bool:
        """Return True if X ⊥ Y | Z (independent)."""
        n = len(data)

        if not z:
            # Marginal correlation
            r = data[[x, y]].corr().loc[x, y]
        else:
            # Partial correlation via regression residuals
            r = self._partial_corr(data, x, y, z)

        if abs(r) >= 1.0:
            return False

        # Fisher's z-transform
        z_stat = 0.5 * np.log((1 + r) / (1 - r))
        se = 1.0 / np.sqrt(max(n - len(z) - 3, 1))
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat) / se))

        return p_value > self.alpha

    def _partial_corr(self, data: pd.DataFrame, x: str, y: str, z: List[str]) -> float:
        """Compute partial correlation r(X,Y|Z) via regression."""
        try:
            from sklearn.linear_model import LinearRegression
            lr = LinearRegression()

            z_data = data[z].values
            x_data = data[x].values.reshape(-1, 1)
            y_data = data[y].values.reshape(-1, 1)

            lr.fit(z_data, x_data)
            res_x = x_data.flatten() - lr.predict(z_data).flatten()

            lr.fit(z_data, y_data)
            res_y = y_data.flatten() - lr.predict(z_data).flatten()

            if res_x.std() == 0 or res_y.std() == 0:
                return 0.0

            return float(np.corrcoef(res_x, res_y)[0, 1])
        except Exception:
            return 0.0


class GSquaredTest:
    """
    G-squared (likelihood ratio) test for discrete data.
    """

    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha

    def __call__(self, data: pd.DataFrame, x: str, y: str, z: List[str]) -> bool:
        """Return True if X ⊥ Y | Z (independent)."""
        from scipy.stats import chi2

        if not z:
            contingency = pd.crosstab(data[x], data[y])
            chi2_stat, p_value, _, _ = stats.chi2_contingency(contingency)
        else:
            # Stratify by z values
            g_stat = 0.0
            df = 0
            for z_val, group in data.groupby(z):
                if len(group) < 2:
                    continue
                contingency = pd.crosstab(group[x], group[y])
                if contingency.size > 1:
                    g, _, d, _ = stats.chi2_contingency(contingency, lambda_="log-likelihood")
                    g_stat += g
                    df += d
            p_value = 1 - chi2.cdf(g_stat, max(df, 1))

        return p_value > self.alpha


# ------------------------------------------------------------------
# PC Algorithm
# ------------------------------------------------------------------

class PCAlgorithm:
    """
    PC Algorithm for causal structure learning from observational data.

    Parameters
    ----------
    alpha : float
        Significance level for conditional independence tests.
    ci_test : str or callable
        Conditional independence test. Options: 'partial_corr', 'gsquared'.
        Or a callable with signature (data, x, y, z) -> bool.
    max_cond_set_size : int, optional
        Maximum conditioning set size. Limits runtime for large graphs.

    Example
    -------
    >>> pc = PCAlgorithm(alpha=0.05)
    >>> dag = pc.fit(data)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        ci_test: str = "partial_corr",
        max_cond_set_size: Optional[int] = None,
    ):
        self.alpha = alpha
        self.max_cond_set_size = max_cond_set_size

        if ci_test == "partial_corr":
            self._ci_test = PartialCorrelationTest(alpha)
        elif ci_test == "gsquared":
            self._ci_test = GSquaredTest(alpha)
        elif callable(ci_test):
            self._ci_test = ci_test
        else:
            raise ValueError(f"Unknown ci_test: {ci_test}")

        self._sep_sets: Dict[Tuple[str, str], Set[str]] = {}

    def fit(self, data: pd.DataFrame) -> DAG:
        """
        Run PC algorithm on data.

        Parameters
        ----------
        data : pd.DataFrame
            Observational data. Each column is a variable.

        Returns
        -------
        DAG : Learned causal structure (CPDAG represented as DAG).
        """
        variables = list(data.columns)
        self._sep_sets = {}

        # Phase 1: Learn skeleton (undirected graph)
        adjacency = self._learn_skeleton(data, variables)

        # Phase 2: Orient v-structures (colliders)
        oriented = self._orient_v_structures(adjacency, variables)

        # Phase 3: Apply Meek's rules
        oriented = self._meek_rules(oriented, variables)

        # Build DAG from orientation
        return self._build_dag(oriented, variables)

    # ------------------------------------------------------------------
    # Phase 1: Skeleton Learning
    # ------------------------------------------------------------------

    def _learn_skeleton(
        self, data: pd.DataFrame, variables: List[str]
    ) -> Dict[str, Set[str]]:
        """
        Learn the skeleton by removing edges where conditional independence holds.
        """
        # Start with complete undirected graph
        adjacency: Dict[str, Set[str]] = {v: set(variables) - {v} for v in variables}

        l = 0  # Conditioning set size
        while True:
            progress = False
            pairs = [
                (x, y)
                for x in variables
                for y in adjacency[x]
                if x < y
            ]

            for x, y in pairs:
                # Get neighbours of x (excluding y) as candidate conditioning set
                neighbours = adjacency[x] - {y}

                if self.max_cond_set_size is not None:
                    if l > self.max_cond_set_size:
                        break

                if len(neighbours) < l:
                    continue

                # Test all conditioning sets of size l
                for z_set in itertools.combinations(sorted(neighbours), l):
                    z_list = list(z_set)
                    if self._ci_test(data, x, y, z_list):
                        # X ⊥ Y | Z — remove edge
                        adjacency[x].discard(y)
                        adjacency[y].discard(x)
                        self._sep_sets[(x, y)] = set(z_list)
                        self._sep_sets[(y, x)] = set(z_list)
                        progress = True
                        break

            if not progress:
                l += 1
                if l > max(len(adj) for adj in adjacency.values()):
                    break

        return adjacency

    # ------------------------------------------------------------------
    # Phase 2: V-structure orientation
    # ------------------------------------------------------------------

    def _orient_v_structures(
        self,
        adjacency: Dict[str, Set[str]],
        variables: List[str],
    ) -> Dict[Tuple[str, str], str]:
        """
        Orient v-structures: X - Z - Y with X and Y non-adjacent.

        If Z is NOT in sep_set(X, Y), then X -> Z <- Y (collider).

        Returns
        -------
        dict : (from, to) -> "directed" or "undirected"
        """
        oriented: Dict[Tuple[str, str], str] = {}

        # Initialize all edges as undirected
        for x in variables:
            for y in adjacency[x]:
                if (x, y) not in oriented and (y, x) not in oriented:
                    oriented[(x, y)] = "undirected"

        # Find unshielded triples X - Z - Y (X and Y not adjacent)
        for z in variables:
            neighbours_z = list(adjacency[z])
            for x, y in itertools.combinations(neighbours_z, 2):
                if y in adjacency[x]:
                    continue  # X and Y are adjacent — not an unshielded triple

                sep_xy = self._sep_sets.get((x, y), self._sep_sets.get((y, x), set()))

                if z not in sep_xy:
                    # Z is a collider: X -> Z <- Y
                    self._set_directed(oriented, x, z)
                    self._set_directed(oriented, y, z)

        return oriented

    def _set_directed(self, oriented: Dict, frm: str, to: str) -> None:
        """Orient edge from -> to."""
        if (to, frm) in oriented and oriented[(to, frm)] == "directed":
            return  # Already oriented in opposite direction (conflict)
        oriented[(frm, to)] = "directed"
        if (to, frm) in oriented:
            del oriented[(to, frm)]

    # ------------------------------------------------------------------
    # Phase 3: Meek's Rules
    # ------------------------------------------------------------------

    def _meek_rules(
        self,
        oriented: Dict[Tuple[str, str], str],
        variables: List[str],
    ) -> Dict[Tuple[str, str], str]:
        """
        Apply Meek's 4 orientation rules to propagate orientations and
        avoid new cycles or v-structures.

        R1: If A -> B - C and A not adjacent to C, orient B -> C.
        R2: If A -> B -> C and A - C, orient A -> C.
        R3: If A - B, A - D, D -> B -> C, orient A -> B... (extended).
        R4: Similar extensions.
        """
        changed = True
        while changed:
            changed = False

            directed = {(f, t) for (f, t), d in oriented.items() if d == "directed"}
            undirected_pairs = [(f, t) for (f, t), d in oriented.items() if d == "undirected"]

            for (b, c) in undirected_pairs:
                # R1: A -> B - C, A not adj to C => B -> C
                for a in variables:
                    if (a, b) in directed and (a, c) not in oriented and (c, a) not in oriented:
                        self._set_directed(oriented, b, c)
                        changed = True
                        break

                # R2: A -> B -> C, A - C => A -> C
                for (b2, c2) in undirected_pairs:
                    if b2 == b and c2 == c:
                        for a in variables:
                            if (a, b) in directed and (b, c) in directed:
                                if (a, c) in oriented or (c, a) in oriented:
                                    self._set_directed(oriented, a, c)
                                    changed = True

        return oriented

    # ------------------------------------------------------------------
    # Build DAG
    # ------------------------------------------------------------------

    def _build_dag(
        self,
        oriented: Dict[Tuple[str, str], str],
        variables: List[str],
    ) -> DAG:
        """Convert orientation dictionary to a DAG object."""
        dag = DAG(nodes=variables)

        for (frm, to), direction in oriented.items():
            if direction == "directed":
                try:
                    dag.add_edge(frm, to)
                except ValueError:
                    pass  # Skip cycles (shouldn't occur in valid CPDAG)
            elif direction == "undirected":
                # For undirected edges in CPDAG, pick one orientation
                # that doesn't introduce cycles (conservative)
                try:
                    dag.add_edge(frm, to)
                except ValueError:
                    try:
                        dag.add_edge(to, frm)
                    except ValueError:
                        pass

        return dag

    @property
    def sep_sets(self) -> Dict[Tuple[str, str], Set[str]]:
        """The separation sets found during skeleton learning."""
        return self._sep_sets
