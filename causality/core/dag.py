"""
Directed Acyclic Graph (DAG) for causal modeling.

Supports:
- Graph construction and validation (acyclicity)
- d-separation queries (via Bayes Ball / Reachability)
- Graph mutilation for do-operator (removing incoming edges)
- Markov blanket and ancestry queries
- Topological ordering
"""

from __future__ import annotations

import itertools
from collections import defaultdict, deque
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import networkx as nx


class DAG:
    """
    A Directed Acyclic Graph representing a causal structure.

    Nodes represent variables; directed edges X -> Y mean X is a direct cause of Y.
    """

    def __init__(self, nodes: Optional[List[str]] = None, edges: Optional[List[Tuple[str, str]]] = None):
        self._graph = nx.DiGraph()
        if nodes:
            self._graph.add_nodes_from(nodes)
        if edges:
            self._graph.add_edges_from(edges)
            self._assert_acyclic()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def add_node(self, name: str, **attrs: Any) -> None:
        self._graph.add_node(name, **attrs)

    def add_edge(self, parent: str, child: str, **attrs: Any) -> None:
        """Add a directed edge parent -> child."""
        self._graph.add_edge(parent, child, **attrs)
        self._assert_acyclic()

    def remove_edge(self, parent: str, child: str) -> None:
        if self._graph.has_edge(parent, child):
            self._graph.remove_edge(parent, child)

    def remove_node(self, name: str) -> None:
        self._graph.remove_node(name)

    def _assert_acyclic(self) -> None:
        if not nx.is_directed_acyclic_graph(self._graph):
            raise ValueError("Adding this edge would introduce a cycle. The graph must remain a DAG.")

    # ------------------------------------------------------------------
    # Basic queries
    # ------------------------------------------------------------------

    @property
    def nodes(self) -> List[str]:
        return list(self._graph.nodes)

    @property
    def edges(self) -> List[Tuple[str, str]]:
        return list(self._graph.edges)

    def parents(self, node: str) -> List[str]:
        return list(self._graph.predecessors(node))

    def children(self, node: str) -> List[str]:
        return list(self._graph.successors(node))

    def ancestors(self, node: str) -> Set[str]:
        return nx.ancestors(self._graph, node)

    def descendants(self, node: str) -> Set[str]:
        return nx.descendants(self._graph, node)

    def topological_order(self) -> List[str]:
        return list(nx.topological_sort(self._graph))

    def markov_blanket(self, node: str) -> Set[str]:
        """Parents, children, and co-parents (other parents of children)."""
        mb: Set[str] = set()
        mb.update(self.parents(node))
        for child in self.children(node):
            mb.add(child)
            mb.update(self.parents(child))
        mb.discard(node)
        return mb

    # ------------------------------------------------------------------
    # d-Separation (Bayes Ball algorithm)
    # ------------------------------------------------------------------

    def d_separated(self, x: Set[str], y: Set[str], z: Set[str]) -> bool:
        """
        Return True if X is d-separated from Y given Z in this DAG.

        Uses networkx's d-separation implementation.
        d-separation implies conditional independence under any faithful distribution.
        """
        try:
            # networkx >= 2.6 uses is_d_separator
            return nx.is_d_separator(self._graph, x, y, z)
        except AttributeError:
            # Fallback for older versions
            return nx.d_separated(self._graph, x, y, z)

    def d_connected(self, x: Set[str], y: Set[str], z: Set[str]) -> bool:
        return not self.d_separated(x, y, z)

    # ------------------------------------------------------------------
    # Do-operator: Graph mutilation
    # ------------------------------------------------------------------

    def do(self, interventions: Iterable[str]) -> "DAG":
        """
        Return a new DAG representing the mutilated graph G_do(X=x).

        The do-operator removes ALL incoming edges to each intervened variable,
        cutting it free from its natural causes (Pearl, 2000).
        This is the graph-level representation of an intervention.
        """
        mutilated = DAG()
        mutilated._graph = self._graph.copy()
        for var in interventions:
            if var in mutilated._graph:
                in_edges = list(mutilated._graph.in_edges(var))
                mutilated._graph.remove_edges_from(in_edges)
        return mutilated

    def do_z_bar(self, z_nodes: Iterable[str]) -> "DAG":
        """
        G_{Z̄}: Remove outgoing edges from Z (used in do-calculus Rule 2/3).
        """
        mutilated = DAG()
        mutilated._graph = self._graph.copy()
        for var in z_nodes:
            if var in mutilated._graph:
                out_edges = list(mutilated._graph.out_edges(var))
                mutilated._graph.remove_edges_from(out_edges)
        return mutilated

    def do_z_w_bar(self, z_nodes: Iterable[str], w_nodes: Iterable[str]) -> "DAG":
        """
        G_{Z̄(W)}: Remove outgoing edges from Z nodes that do NOT have W ancestors.
        Used in do-calculus Rule 3.
        """
        w_set = set(w_nodes)
        mutilated = DAG()
        mutilated._graph = self._graph.copy()
        for z in z_nodes:
            for _, child in list(mutilated._graph.out_edges(z)):
                # Remove edge unless child is an ancestor of some W
                child_descendants = nx.descendants(mutilated._graph, child) | {child}
                if not child_descendants.intersection(w_set):
                    mutilated._graph.remove_edge(z, child)
        return mutilated

    # ------------------------------------------------------------------
    # Path and connectivity queries
    # ------------------------------------------------------------------

    def has_path(self, source: str, target: str) -> bool:
        return nx.has_path(self._graph, source, target)

    def all_directed_paths(self, source: str, target: str) -> List[List[str]]:
        return list(nx.all_simple_paths(self._graph, source, target))

    def backdoor_paths(self, treatment: str, outcome: str) -> List[List[str]]:
        """
        Find all backdoor paths from treatment to outcome.
        A backdoor path starts with an arrow INTO the treatment node.
        Returns paths in the UNDIRECTED sense (not following arrow direction).
        """
        undirected = self._graph.to_undirected()
        all_paths = list(nx.all_simple_paths(undirected, treatment, outcome))
        backdoor = []
        for path in all_paths:
            if len(path) >= 2:
                # Backdoor: second node on path is a parent of treatment
                if self._graph.has_edge(path[1], path[0]):
                    backdoor.append(path)
        return backdoor

    # ------------------------------------------------------------------
    # Collider detection
    # ------------------------------------------------------------------

    def is_collider(self, node: str, path: List[str]) -> bool:
        """Check if `node` is a collider on a given path (both neighbours point into it)."""
        idx = path.index(node)
        if idx == 0 or idx == len(path) - 1:
            return False
        prev_node = path[idx - 1]
        next_node = path[idx + 1]
        return self._graph.has_edge(prev_node, node) and self._graph.has_edge(next_node, node)

    def colliders_on_path(self, path: List[str]) -> List[str]:
        return [node for node in path[1:-1] if self.is_collider(node, path)]

    # ------------------------------------------------------------------
    # Serialization / Visualization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": [{"from": u, "to": v} for u, v in self.edges],
        }

    def draw(self, ax=None, title: str = "Causal DAG") -> None:
        """Draw the DAG using matplotlib."""
        try:
            import matplotlib.pyplot as plt
            pos = nx.spring_layout(self._graph, seed=42)
            if ax is None:
                fig, ax = plt.subplots(figsize=(8, 6))
            nx.draw_networkx(
                self._graph,
                pos=pos,
                ax=ax,
                with_labels=True,
                node_color="#4A90D9",
                node_size=1500,
                font_color="white",
                font_size=11,
                arrows=True,
                arrowsize=20,
                edge_color="#555",
            )
            ax.set_title(title)
            ax.axis("off")
        except ImportError:
            print("matplotlib is required for drawing. Install it with: pip install matplotlib")

    def __repr__(self) -> str:
        return f"DAG(nodes={self.nodes}, edges={self.edges})"
