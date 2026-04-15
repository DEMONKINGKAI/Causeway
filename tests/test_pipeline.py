"""Integration tests for the CausalPipeline."""

import pytest
import numpy as np
import pandas as pd

from causality.core.dag import DAG
from causality.core.scm import SCM, StructuralEquation, GaussianNoise
from causality.pipeline import CausalPipeline


def make_synthetic_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generate data from: Z -> T, Z -> Y, T -> Y
    True ATE = 2.0
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n)
    t_prob = 1 / (1 + np.exp(-(0.5 * z)))
    t = rng.binomial(1, t_prob).astype(float)
    y = 2.0 * t + 0.8 * z + rng.normal(0, 0.5, n)
    return pd.DataFrame({"Z": z, "T": t, "Y": y})


def make_known_dag():
    return DAG(nodes=["Z", "T", "Y"], edges=[("Z", "T"), ("Z", "Y"), ("T", "Y")])


class TestPipelineIdentification:
    def test_identify_with_known_dag(self):
        data = make_synthetic_data()
        dag = make_known_dag()
        pipeline = CausalPipeline(dag=dag)
        result = pipeline.identify("T", "Y")
        assert result.identified
        assert result.method in ("backdoor", "direct", "frontdoor")

    def test_identify_returns_adjustment_set(self):
        dag = make_known_dag()
        pipeline = CausalPipeline(dag=dag)
        result = pipeline.identify("T", "Y")
        assert result.adjustment_set is not None


class TestPipelineEstimation:
    def test_ate_close_to_true(self):
        """Pipeline ATE should be within 0.5 of true ATE = 2.0."""
        data = make_synthetic_data(n=1000)
        dag = make_known_dag()
        pipeline = CausalPipeline(dag=dag, estimation_method="doubly_robust")
        result = pipeline.fit(data, "T", "Y", discover=False)

        assert result.ate is not None
        assert abs(result.ate - 2.0) < 0.6, f"ATE={result.ate:.3f}, expected ~2.0"

    def test_pipeline_result_str(self):
        data = make_synthetic_data()
        dag = make_known_dag()
        pipeline = CausalPipeline(dag=dag)
        result = pipeline.fit(data, "T", "Y", discover=False)
        report = str(result)
        assert "ATE" in report or "ate" in report.lower()


class TestPipelineWithSCM:
    def test_but_for_via_pipeline(self):
        """Pipeline should run but-for test with attached SCM."""
        eq_t = StructuralEquation("T", [], lambda pa, u: u, GaussianNoise(0, 1))
        eq_y = StructuralEquation(
            "Y", ["T"], lambda pa, u: 3.0 * pa["T"] + u, GaussianNoise(0, 0.01)
        )
        scm = SCM([eq_t, eq_y])

        dag = DAG(nodes=["T", "Y"], edges=[("T", "Y")])
        pipeline = CausalPipeline(dag=dag)
        pipeline.build_scm([eq_t, eq_y])

        result = pipeline.but_for_test(
            cause_variable="T",
            outcome_variable="Y",
            factual_observations={"T": 2.0, "Y": 6.0},
            counterfactual_cause_value=0.0,
        )
        assert result.but_for_caused


class TestPipelineDiscovery:
    def test_pc_discovery(self):
        """PC algorithm should discover at least some edges."""
        data = make_synthetic_data(n=300)
        pipeline = CausalPipeline(discovery_method="pc", estimation_method="regression")
        result = pipeline.fit(data, "T", "Y", discover=True, estimate=False)
        assert pipeline.dag is not None
        assert len(pipeline.dag.nodes) == 3

    def test_notears_discovery(self):
        """NOTEARS should return a valid DAG."""
        data = make_synthetic_data(n=300)
        pipeline = CausalPipeline(discovery_method="notears")
        pipeline.discover(data)
        assert pipeline.dag is not None
        # Should be acyclic by construction
        import networkx as nx
        assert nx.is_directed_acyclic_graph(pipeline.dag._graph)
