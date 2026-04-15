"""Tests for counterfactual reasoning and 'but for' test."""

import pytest
import numpy as np

from causality.core.scm import SCM, StructuralEquation, GaussianNoise
from causality.core.counterfactual import CounterfactualEngine, ButForTest


def make_linear_scm():
    """
    Simple linear SCM:
      X = U_X
      Y = 2*X + U_Y

    Counterfactual: Y_{X=x'} = 2*x' + U_Y(abducted)
    """
    eq_x = StructuralEquation(
        variable="X",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0, 1),
    )
    eq_y = StructuralEquation(
        variable="Y",
        parents=["X"],
        function=lambda pa, u: 2.0 * pa["X"] + u,
        noise_dist=GaussianNoise(0, 0.01),  # Near-deterministic for easy testing
    )
    return SCM([eq_x, eq_y])


class TestCounterfactualEngine:
    def test_abduction_linear(self):
        """Test noise abduction for linear SCM."""
        scm = make_linear_scm()
        obs = {"X": 3.0, "Y": 7.0}  # Y = 2*3 + 1 => U_Y = 1
        noise = scm.abduct_noise(obs)
        assert abs(noise["Y"] - 1.0) < 1e-6

    def test_counterfactual_linear(self):
        """Y_{X=5} for unit with X=3, Y=7: should be 2*5 + 1 = 11."""
        scm = make_linear_scm()
        engine = CounterfactualEngine(scm)

        obs = {"X": 3.0, "Y": 7.0}
        result = engine.query(
            observations=obs,
            interventions={"X": 5.0},
            outcome="Y",
        )
        # Y_cf = 2*5 + (7 - 2*3) = 10 + 1 = 11
        assert abs(result.counterfactual_outcome - 11.0) < 0.1, \
            f"Expected ~11, got {result.counterfactual_outcome}"

    def test_counterfactual_but_for(self):
        """But for X=3 -> X=0: Y goes from 7 to ~1 (different => caused)."""
        scm = make_linear_scm()
        engine = CounterfactualEngine(scm)

        obs = {"X": 3.0, "Y": 7.0}
        result = engine.query(obs, {"X": 0.0}, "Y")
        assert result.but_for_caused  # Y would have been different

    def test_no_effect_when_no_causal_path(self):
        """If X has no effect on Y, counterfactual Y ≈ factual Y."""
        eq_x = StructuralEquation("X", [], lambda pa, u: u, GaussianNoise(0, 1))
        eq_y = StructuralEquation("Y", [], lambda pa, u: u, GaussianNoise(5, 0.01))
        scm = SCM([eq_x, eq_y])

        engine = CounterfactualEngine(scm)
        obs = {"X": 2.0, "Y": 5.0}
        result = engine.query(obs, {"X": 0.0}, "Y")
        # Y is independent of X, so counterfactual Y ≈ factual Y
        assert abs(result.difference) < 0.5


class TestButForTest:
    def test_but_for_caused(self):
        """X=3 caused Y=7 (but for X=3, Y would have been ~1)."""
        scm = make_linear_scm()
        bf = ButForTest(scm)
        obs = {"X": 3.0, "Y": 7.0}
        result = bf.test("X", "Y", obs, counterfactual_cause_value=0.0)
        assert result.but_for_caused

    def test_but_for_not_caused_no_effect(self):
        """When X has no causal effect on Y, but-for test should be False."""
        eq_x = StructuralEquation("X", [], lambda pa, u: u, GaussianNoise(0, 1))
        eq_y = StructuralEquation("Y", [], lambda pa, u: 5.0 + u, GaussianNoise(0, 0.01))
        scm = SCM([eq_x, eq_y])

        bf = ButForTest(scm)
        obs = {"X": 2.0, "Y": 5.0}
        result = bf.test("X", "Y", obs, counterfactual_cause_value=0.0)
        assert not result.but_for_caused

    def test_result_str(self):
        """ButForResult __str__ should produce a readable report."""
        scm = make_linear_scm()
        bf = ButForTest(scm)
        obs = {"X": 1.0, "Y": 3.0}
        result = bf.test("X", "Y", obs, 0.0)
        report = str(result)
        assert "But For" in report
        assert "Cause" in report or "cause" in report.lower()

    def test_population_pn(self):
        """PN should be in [0, 1]."""
        scm = make_linear_scm()
        bf = ButForTest(scm)
        rng = np.random.default_rng(42)
        result = bf.population_pn(
            treatment="X",
            outcome="Y",
            n_samples=500,
            treatment_val=1.0,
            control_val=0.0,
            rng=rng,
        )
        assert 0.0 <= result.pn <= 1.0
        assert 0.0 <= result.ps <= 1.0
        assert 0.0 <= result.pns <= 1.0
