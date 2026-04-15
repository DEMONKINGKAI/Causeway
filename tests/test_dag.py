"""Tests for DAG core functionality."""

import pytest
from causality.core.dag import DAG


def make_chain_dag():
    """X -> Y -> Z"""
    return DAG(nodes=["X", "Y", "Z"], edges=[("X", "Y"), ("Y", "Z")])


def make_fork_dag():
    """X <- Z -> Y (common cause)"""
    return DAG(nodes=["X", "Y", "Z"], edges=[("Z", "X"), ("Z", "Y")])


def make_collider_dag():
    """X -> Z <- Y (collider)"""
    return DAG(nodes=["X", "Y", "Z"], edges=[("X", "Z"), ("Y", "Z")])


class TestDAGConstruction:
    def test_basic_construction(self):
        dag = DAG(nodes=["A", "B"], edges=[("A", "B")])
        assert "A" in dag.nodes
        assert "B" in dag.nodes
        assert ("A", "B") in dag.edges

    def test_cycle_detection(self):
        dag = DAG(nodes=["A", "B"], edges=[("A", "B")])
        with pytest.raises(ValueError, match="cycle"):
            dag.add_edge("B", "A")

    def test_topological_order(self):
        dag = make_chain_dag()
        order = dag.topological_order()
        assert order.index("X") < order.index("Y")
        assert order.index("Y") < order.index("Z")


class TestDSeparation:
    def test_chain_d_sep(self):
        """In X -> Y -> Z: X ⊥ Z | Y (Y blocks the chain)."""
        dag = make_chain_dag()
        assert dag.d_separated({"X"}, {"Z"}, {"Y"})

    def test_chain_d_connected(self):
        """In X -> Y -> Z: X NOT ⊥ Z | {} (unblocked)."""
        dag = make_chain_dag()
        assert not dag.d_separated({"X"}, {"Z"}, set())

    def test_fork_d_sep(self):
        """In X <- Z -> Y: X ⊥ Y | Z (Z blocks the fork)."""
        dag = make_fork_dag()
        assert dag.d_separated({"X"}, {"Y"}, {"Z"})

    def test_fork_d_connected(self):
        """In X <- Z -> Y: X NOT ⊥ Y | {} (unblocked fork)."""
        dag = make_fork_dag()
        assert not dag.d_separated({"X"}, {"Y"}, set())

    def test_collider_d_sep(self):
        """In X -> Z <- Y: X ⊥ Y | {} (collider blocks by default)."""
        dag = make_collider_dag()
        assert dag.d_separated({"X"}, {"Y"}, set())

    def test_collider_opens_when_conditioned(self):
        """In X -> Z <- Y: X NOT ⊥ Y | Z (conditioning on collider opens path)."""
        dag = make_collider_dag()
        assert not dag.d_separated({"X"}, {"Y"}, {"Z"})


class TestDoOperator:
    def test_do_removes_incoming_edges(self):
        """do(Y) should remove X -> Y but keep Y -> Z."""
        dag = make_chain_dag()
        mutilated = dag.do(["Y"])
        assert ("X", "Y") not in mutilated.edges
        assert ("Y", "Z") in mutilated.edges

    def test_do_makes_d_separated(self):
        """After do(Y), X and Z become d-separated."""
        dag = make_chain_dag()
        mutilated = dag.do(["Y"])
        # X -> Y -> Z but incoming to Y removed, so X and Y are disconnected
        assert mutilated.d_separated({"X"}, {"Z"}, set())


class TestMarkovBlanket:
    def test_markov_blanket(self):
        """MB of Y in X -> Y -> Z should include X and Z."""
        dag = make_chain_dag()
        mb = dag.markov_blanket("Y")
        assert "X" in mb
        assert "Z" in mb

    def test_ancestors(self):
        dag = make_chain_dag()
        anc = dag.ancestors("Z")
        assert "X" in anc
        assert "Y" in anc

    def test_descendants(self):
        dag = make_chain_dag()
        desc = dag.descendants("X")
        assert "Y" in desc
        assert "Z" in desc
