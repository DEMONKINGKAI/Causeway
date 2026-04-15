"""
Counterfactual Reasoning and the 'But For' Test.

Counterfactuals ask: "What would have happened had things been different?"

The 'But For' Test (Necessary Causation)
=========================================
In law and philosophy, X is a cause of Y if: "but for X, Y would not have occurred."
Formally: Y_x=0 = 0 (the outcome under the counterfactual where X did not occur is 0).

This requires individual-level counterfactual reasoning, which SCMs support through
the three-step Abduction-Action-Prediction (AAP) procedure:

Step 1 — ABDUCTION:
    Update the distribution of exogenous noise U given the observed evidence e:
    P(U | E=e)  →  infer the specific noise values that generated the observation.

Step 2 — ACTION (Intervention):
    Modify the SCM by applying the counterfactual intervention (mutilate the graph):
    Replace structural equations for intervened variables with constants.

Step 3 — PREDICTION:
    Compute the outcome in the modified SCM with the abducted noise values:
    Y_{x=x'} = value of Y in the modified SCM with U = abducted values.

Reference: Pearl (2000), Chapter 7; Halpern (2016), "Actual Causality"

Probability of Necessity (PN)
==============================
PN = P(Y_{x=0} = 0 | X=1, Y=1)
= Probability that Y would NOT have occurred had X not occurred,
  given that X=1 and Y=1 actually occurred.

Probability of Sufficiency (PS)
================================
PS = P(Y_{x=1} = 1 | X=0, Y=0)
= Probability that Y WOULD have occurred had X occurred,
  given that X=0 and Y=0 actually occurred.

Probability of Necessity AND Sufficiency (PNS)
================================================
PNS = P(Y_{x=1} = 1, Y_{x=0} = 0)
= Probability that X was both necessary and sufficient for Y.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from causality.core.scm import SCM


# ------------------------------------------------------------------
# Result types
# ------------------------------------------------------------------

@dataclass
class CounterfactualResult:
    """
    Result of a counterfactual query Y_{X=x'}(u).

    Attributes
    ----------
    factual_outcome : float
        The actual observed outcome Y(u).
    counterfactual_outcome : float
        The counterfactual outcome Y_{X=x'}(u).
    difference : float
        counterfactual_outcome - factual_outcome (causal effect for this unit).
    but_for_caused : bool
        True if but-for causation holds: the outcome would have been different
        had the cause not occurred.
    abducted_noise : dict
        The inferred exogenous noise values.
    """
    factual_outcome: float
    counterfactual_outcome: float
    difference: float
    but_for_caused: bool
    abducted_noise: Dict[str, float] = field(default_factory=dict)
    query_str: str = ""

    def __str__(self) -> str:
        lines = [
            f"Counterfactual Query: {self.query_str}",
            f"  Factual outcome:        {self.factual_outcome:.4f}",
            f"  Counterfactual outcome: {self.counterfactual_outcome:.4f}",
            f"  Individual causal effect: {self.difference:+.4f}",
            f"  'But for' causation:    {'YES' if self.but_for_caused else 'NO'}",
        ]
        return "\n".join(lines)


@dataclass
class ProbabilisticCausationResult:
    """
    Probabilistic causation measures (PN, PS, PNS).
    """
    pns: float  # Probability of Necessity and Sufficiency
    pn: float   # Probability of Necessity
    ps: float   # Probability of Sufficiency
    treatment: str
    outcome: str
    treatment_val: float
    control_val: float

    def __str__(self) -> str:
        return (
            f"Probabilistic Causation: {self.treatment} -> {self.outcome}\n"
            f"  PNS (Necessity & Sufficiency): {self.pns:.4f}\n"
            f"  PN  (Necessity):               {self.pn:.4f}\n"
            f"  PS  (Sufficiency):             {self.ps:.4f}\n"
            f"  Interpretation:\n"
            f"    PN={self.pn:.2f}: Given {self.treatment}=1 and {self.outcome}=1 occurred,\n"
            f"      probability that Y would NOT have occurred if {self.treatment}=0.\n"
            f"    PS={self.ps:.2f}: Given {self.treatment}=0 and {self.outcome}=0 occurred,\n"
            f"      probability that Y WOULD have occurred if {self.treatment}=1."
        )


# ------------------------------------------------------------------
# Counterfactual Engine
# ------------------------------------------------------------------

class CounterfactualEngine:
    """
    Performs counterfactual reasoning over an SCM.

    Uses the Abduction-Action-Prediction (AAP) procedure.

    Parameters
    ----------
    scm : SCM
        The Structural Causal Model.
    """

    def __init__(self, scm: SCM):
        self.scm = scm

    def query(
        self,
        observations: Dict[str, float],
        interventions: Dict[str, float],
        outcome: str,
        but_for_threshold: float = 0.0,
    ) -> CounterfactualResult:
        """
        Answer a counterfactual query: "What would Y have been, given we observed
        evidence E=e, had we intervened with do(X=x')?"

        Parameters
        ----------
        observations : dict
            Factual observations for the unit: {variable: value}.
            These are the observed facts about this specific unit/individual.
        interventions : dict
            Counterfactual interventions: {variable: counterfactual_value}.
        outcome : str
            The variable whose counterfactual value we query.
        but_for_threshold : float
            How different the counterfactual must be from the factual
            to count as 'but for' causation. Default 0 (any difference).

        Returns
        -------
        CounterfactualResult
        """
        # ----------------------------------------------------------------
        # Step 1: ABDUCTION
        # Infer noise values U consistent with the observed evidence.
        # ----------------------------------------------------------------
        abducted_noise = self.scm.abduct_noise(observations)

        # ----------------------------------------------------------------
        # Step 2: ACTION
        # Apply the counterfactual intervention to the SCM.
        # ----------------------------------------------------------------
        intervened_scm = self.scm.do(interventions)

        # ----------------------------------------------------------------
        # Step 3: PREDICTION
        # Evaluate the outcome in the modified SCM with abducted noise.
        # ----------------------------------------------------------------
        cf_samples = intervened_scm.sample(
            n=1,
            noise_values={k: np.array([v]) for k, v in abducted_noise.items()},
        )
        counterfactual_outcome = float(cf_samples[outcome][0])

        # Factual outcome from observations
        factual_outcome = float(observations.get(outcome, np.nan))

        difference = counterfactual_outcome - factual_outcome
        but_for_caused = abs(difference) > but_for_threshold

        # Query string for display
        obs_str = ", ".join(f"{k}={v}" for k, v in observations.items())
        int_str = ", ".join(f"do({k}={v})" for k, v in interventions.items())
        query_str = f"E[{outcome} | {int_str}] given evidence ({obs_str})"

        return CounterfactualResult(
            factual_outcome=factual_outcome,
            counterfactual_outcome=counterfactual_outcome,
            difference=difference,
            but_for_caused=but_for_caused,
            abducted_noise=abducted_noise,
            query_str=query_str,
        )

    def population_counterfactual(
        self,
        data: Dict[str, np.ndarray],
        interventions: Dict[str, float],
        outcome: str,
    ) -> np.ndarray:
        """
        Compute individual counterfactual outcomes for each unit in the dataset.

        Returns array of counterfactual outcomes Y_{X=x'} for each unit.
        """
        n = len(next(iter(data.values())))
        cf_outcomes = np.zeros(n)

        for i in range(n):
            obs = {var: float(data[var][i]) for var in data}
            result = self.query(obs, interventions, outcome)
            cf_outcomes[i] = result.counterfactual_outcome

        return cf_outcomes


# ------------------------------------------------------------------
# 'But For' Test
# ------------------------------------------------------------------

class ButForTest:
    """
    Implements the 'but for' (sine qua non) test for factual causation.

    The 'but for' test asks: "But for the defendant's action X,
    would the outcome Y have occurred?"

    X caused Y (in the 'but for' sense) if:
      Y_{X=factual_x}(u) = factual_y  (what happened)
      Y_{X=counterfactual_x}(u) ≠ factual_y  (what would have happened)

    In other words: the cause was NECESSARY for the outcome.

    Parameters
    ----------
    scm : SCM
        The Structural Causal Model.
    """

    def __init__(self, scm: SCM):
        self.scm = scm
        self._engine = CounterfactualEngine(scm)

    def test(
        self,
        cause_variable: str,
        outcome_variable: str,
        factual_observations: Dict[str, float],
        counterfactual_cause_value: float,
        outcome_threshold: float = 0.0,
    ) -> "ButForResult":
        """
        Run the 'but for' test.

        Parameters
        ----------
        cause_variable : str
            The alleged cause (e.g., "medication", "defendant_action").
        outcome_variable : str
            The outcome (e.g., "death", "damage").
        factual_observations : dict
            What actually happened: {variable: value for all observed variables}.
        counterfactual_cause_value : float
            The alternative (counterfactual) value of the cause.
            E.g., if the cause was X=1 (took medication), counterfactual is X=0.
        outcome_threshold : float
            Minimum difference in outcome to conclude but-for causation.

        Returns
        -------
        ButForResult
        """
        factual_cause = factual_observations.get(cause_variable)
        factual_outcome = factual_observations.get(outcome_variable)

        if factual_cause is None:
            raise ValueError(f"Cause variable '{cause_variable}' not in observations.")
        if factual_outcome is None:
            raise ValueError(f"Outcome variable '{outcome_variable}' not in observations.")

        # Run the counterfactual query
        cf_result = self._engine.query(
            observations=factual_observations,
            interventions={cause_variable: counterfactual_cause_value},
            outcome=outcome_variable,
            but_for_threshold=outcome_threshold,
        )

        return ButForResult(
            cause_variable=cause_variable,
            outcome_variable=outcome_variable,
            factual_cause=factual_cause,
            counterfactual_cause=counterfactual_cause_value,
            factual_outcome=factual_outcome,
            counterfactual_outcome=cf_result.counterfactual_outcome,
            but_for_caused=cf_result.but_for_caused,
            cf_result=cf_result,
        )

    def population_pn(
        self,
        treatment: str,
        outcome: str,
        n_samples: int = 10_000,
        treatment_val: float = 1.0,
        control_val: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> ProbabilisticCausationResult:
        """
        Estimate Probability of Necessity (PN), Sufficiency (PS), and PNS
        via Monte Carlo simulation from the SCM.

        PN  = P(Y_{x=0}=0 | X=1, Y=1)
        PS  = P(Y_{x=1}=1 | X=0, Y=0)
        PNS = P(Y_{x=1}=1, Y_{x=0}=0)
        """
        rng = rng or np.random.default_rng()

        # Sample from observational distribution
        obs_samples, noise_samples = self.scm.sample(n_samples, rng=rng, return_noise=True)

        # For each unit, compute counterfactual Y_{x=1} and Y_{x=0}
        scm_do1 = self.scm.do({treatment: treatment_val})
        scm_do0 = self.scm.do({treatment: control_val})

        y_do1 = np.zeros(n_samples)
        y_do0 = np.zeros(n_samples)

        for i in range(n_samples):
            unit_noise = {k: np.array([v[i]]) for k, v in noise_samples.items()}
            s1 = scm_do1.sample(1, noise_values=unit_noise)
            s0 = scm_do0.sample(1, noise_values=unit_noise)
            y_do1[i] = s1[outcome][0]
            y_do0[i] = s0[outcome][0]

        x_vals = obs_samples[treatment]
        y_vals = obs_samples[outcome]

        # Binarize outcomes if needed
        y_do1_bin = (y_do1 > 0.5).astype(float)
        y_do0_bin = (y_do0 > 0.5).astype(float)
        y_bin = (y_vals > 0.5).astype(float)
        x_bin = (x_vals > 0.5).astype(float)

        # PNS = P(Y_{x=1}=1, Y_{x=0}=0)
        pns = np.mean((y_do1_bin == 1) & (y_do0_bin == 0))

        # PN = P(Y_{x=0}=0 | X=1, Y=1)
        mask_x1_y1 = (x_bin == 1) & (y_bin == 1)
        pn = np.mean(y_do0_bin[mask_x1_y1] == 0) if mask_x1_y1.any() else 0.0

        # PS = P(Y_{x=1}=1 | X=0, Y=0)
        mask_x0_y0 = (x_bin == 0) & (y_bin == 0)
        ps = np.mean(y_do1_bin[mask_x0_y0] == 1) if mask_x0_y0.any() else 0.0

        return ProbabilisticCausationResult(
            pns=float(pns),
            pn=float(pn),
            ps=float(ps),
            treatment=treatment,
            outcome=outcome,
            treatment_val=treatment_val,
            control_val=control_val,
        )


# ------------------------------------------------------------------
# But For Result
# ------------------------------------------------------------------

@dataclass
class ButForResult:
    """
    Result of a 'but for' causation test.
    """
    cause_variable: str
    outcome_variable: str
    factual_cause: float
    counterfactual_cause: float
    factual_outcome: float
    counterfactual_outcome: float
    but_for_caused: bool
    cf_result: CounterfactualResult

    def __str__(self) -> str:
        verdict = "CAUSED" if self.but_for_caused else "DID NOT CAUSE"
        return (
            f"'But For' Test\n"
            f"{'=' * 50}\n"
            f"Cause:   {self.cause_variable} = {self.factual_cause} (factual)\n"
            f"         {self.cause_variable} = {self.counterfactual_cause} (counterfactual)\n"
            f"Outcome: {self.outcome_variable} = {self.factual_outcome:.4f} (factual)\n"
            f"         {self.outcome_variable} = {self.counterfactual_outcome:.4f} (counterfactual)\n"
            f"\nVerdict: {self.cause_variable}={self.factual_cause} {verdict} {self.outcome_variable}\n"
            f"  'But for' {self.cause_variable}={self.factual_cause}, "
            f"{self.outcome_variable} would have been {self.counterfactual_outcome:.4f} "
            f"instead of {self.factual_outcome:.4f}.\n"
        )


# Optional import for type hints
try:
    from typing import Optional
except ImportError:
    pass
