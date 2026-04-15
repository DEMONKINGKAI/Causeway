"""
'But For' Test Examples.

Demonstrates the 'but for' (sine qua non) causation test in various scenarios.

Scenarios:
  1. Legal: "But for the defendant's speeding, would the accident have occurred?"
  2. Medical: "But for the medication, would the patient have recovered?"
  3. Policy: "But for the job training program, would the person have been employed?"

The 'but for' test uses the three-step AAP (Abduction-Action-Prediction) procedure:
  1. Abduction: Infer noise values consistent with observed facts
  2. Action: Apply counterfactual intervention
  3. Prediction: Compute outcome in the modified world
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from causality.core.scm import SCM, StructuralEquation, GaussianNoise
from causality.core.counterfactual import ButForTest, CounterfactualEngine


# =============================================================================
# Scenario 1: Legal — Traffic Accident
# =============================================================================

def scenario_legal():
    """
    Legal scenario: Did defendant's speeding CAUSE the accident?

    Variables:
      Speed     = defendant's speed (1=speeding, 0=normal)
      RoadWet   = road conditions (1=wet, 0=dry)
      Accident  = accident occurred (continuous severity)

    Causal structure: Speed -> Accident, RoadWet -> Accident
    Structural equations:
      Speed    = U_speed               [defendant's choice]
      RoadWet  = U_wet                 [weather, exogenous]
      Accident = 0.7*Speed + 0.4*RoadWet + U_acc
    """
    print("\n" + "=" * 60)
    print("SCENARIO 1: Legal - Traffic Accident")
    print("=" * 60)
    print("Question: 'But for the defendant's speeding, would")
    print("          the accident have occurred?'")

    eq_speed = StructuralEquation(
        variable="Speed",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0, 1),
    )
    eq_wet = StructuralEquation(
        variable="RoadWet",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0, 1),
    )
    eq_accident = StructuralEquation(
        variable="Accident",
        parents=["Speed", "RoadWet"],
        function=lambda pa, u: 0.7 * pa["Speed"] + 0.4 * pa["RoadWet"] + u,
        noise_dist=GaussianNoise(0, 0.2),
    )

    scm = SCM([eq_speed, eq_wet, eq_accident])
    bf_test = ButForTest(scm)

    # Facts: defendant was speeding, road was wet, serious accident occurred
    facts = {
        "Speed": 1.0,       # Defendant was speeding
        "RoadWet": 0.8,     # Road was quite wet
        "Accident": 1.2,    # Serious accident (> 1.0 = serious)
    }

    result = bf_test.test(
        cause_variable="Speed",
        outcome_variable="Accident",
        factual_observations=facts,
        counterfactual_cause_value=0.0,  # Had the defendant NOT been speeding
    )
    print(result)

    # Also test: did the wet road cause it?
    print("Also testing: Did the wet road cause the accident?")
    result_wet = bf_test.test(
        cause_variable="RoadWet",
        outcome_variable="Accident",
        factual_observations=facts,
        counterfactual_cause_value=0.0,
    )
    print(result_wet)


# =============================================================================
# Scenario 2: Medical — Medication Recovery
# =============================================================================

def scenario_medical():
    """
    Medical scenario: Did medication cause recovery?

    Variables:
      Severity   = disease severity at admission (continuous, 0-2)
      Medication = received medication (1=yes, 0=no)
      Recovery   = recovery score (higher = better)

    Structure: Severity -> Medication, Severity -> Recovery, Medication -> Recovery
    (Severity is a confounder)
    """
    print("\n" + "=" * 60)
    print("SCENARIO 2: Medical - Medication Recovery")
    print("=" * 60)
    print("Question: 'But for the medication, would the patient")
    print("          have recovered?'")

    eq_severity = StructuralEquation(
        variable="Severity",
        parents=[],
        function=lambda pa, u: max(0, u),
        noise_dist=GaussianNoise(1.0, 0.5),
    )
    eq_medication = StructuralEquation(
        variable="Medication",
        parents=["Severity"],
        function=lambda pa, u: float((pa["Severity"] * 0.6 + u) > 0.5),
        noise_dist=GaussianNoise(0, 0.3),
    )
    eq_recovery = StructuralEquation(
        variable="Recovery",
        parents=["Medication", "Severity"],
        function=lambda pa, u: 50 + 20 * pa["Medication"] - 15 * pa["Severity"] + u,
        noise_dist=GaussianNoise(0, 3),
    )

    scm = SCM([eq_severity, eq_medication, eq_recovery])
    bf_test = ButForTest(scm)

    # Patient A: severe disease, got medication, recovered well
    patient_a = {
        "Severity": 1.5,
        "Medication": 1.0,
        "Recovery": 58.0,
    }

    print("\nPatient A (severe, medicated, recovered well):")
    result_a = bf_test.test(
        cause_variable="Medication",
        outcome_variable="Recovery",
        factual_observations=patient_a,
        counterfactual_cause_value=0.0,
    )
    print(result_a)

    # Patient B: mild disease, got medication, recovered
    patient_b = {
        "Severity": 0.3,
        "Medication": 1.0,
        "Recovery": 67.0,
    }

    print("\nPatient B (mild disease, medicated):")
    result_b = bf_test.test(
        cause_variable="Medication",
        outcome_variable="Recovery",
        factual_observations=patient_b,
        counterfactual_cause_value=0.0,
    )
    print(result_b)

    # Probability of Necessity across population
    print("\nPopulation-level Probability of Necessity:")
    rng = np.random.default_rng(42)
    prob_result = bf_test.population_pn(
        treatment="Medication",
        outcome="Recovery",
        n_samples=2000,
        treatment_val=1.0,
        control_val=0.0,
        rng=rng,
    )
    print(prob_result)


# =============================================================================
# Scenario 3: Policy — Job Training
# =============================================================================

def scenario_policy():
    """
    Policy evaluation: Did job training cause employment?

    Variables:
      Education  = years of education (confounder)
      Training   = participated in job training program
      Employed   = employed 6 months later

    True causal effect: Training -> Employed (+0.3 probability)
    """
    print("\n" + "=" * 60)
    print("SCENARIO 3: Policy - Job Training Program")
    print("=" * 60)
    print("Question: 'But for the job training, would this person")
    print("          be employed?'")

    eq_education = StructuralEquation(
        variable="Education",
        parents=[],
        function=lambda pa, u: max(8, 12 + u),  # Min 8 years
        noise_dist=GaussianNoise(0, 2),
    )
    eq_training = StructuralEquation(
        variable="Training",
        parents=["Education"],
        function=lambda pa, u: float((-0.1 * pa["Education"] + u) > 0.0),
        # Less educated more likely to enter training
        noise_dist=GaussianNoise(0, 0.5),
    )
    eq_employed = StructuralEquation(
        variable="Employed",
        parents=["Training", "Education"],
        function=lambda pa, u: float((0.3 * pa["Training"] + 0.05 * pa["Education"] + u) > 0.5),
        noise_dist=GaussianNoise(0, 0.3),
    )

    scm = SCM([eq_education, eq_training, eq_employed])
    bf_test = ButForTest(scm)
    engine = CounterfactualEngine(scm)

    # Individual: low education, did training, got employed
    individual = {
        "Education": 10.0,
        "Training": 1.0,
        "Employed": 1.0,
    }

    print("\nIndividual: 10 years education, participated in training, got employed:")
    result = bf_test.test(
        cause_variable="Training",
        outcome_variable="Employed",
        factual_observations=individual,
        counterfactual_cause_value=0.0,
    )
    print(result)

    # What if they had gotten MORE education instead of training?
    print("\nCounterfactual: What if they had 14 years of education instead?")
    cf_result = engine.query(
        observations=individual,
        interventions={"Education": 14.0},
        outcome="Employed",
    )
    print(cf_result)


# =============================================================================
# Main
# =============================================================================

def main():
    print("'BUT FOR' CAUSATION TEST DEMONSTRATIONS")
    print("Based on Pearl's Counterfactual Theory (AAP Procedure)")
    print("Reference: Pearl (2000), Causality, Ch. 7")

    scenario_legal()
    scenario_medical()
    scenario_policy()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("""
The 'but for' test uses the SCM's Abduction-Action-Prediction procedure:

  STEP 1 - ABDUCTION:
    Infer exogenous noise U from observed facts (E=e).
    For additive noise models: U_i = V_i - f_i(Pa(V_i))

  STEP 2 - ACTION:
    Apply the counterfactual intervention: modify the SCM with do(X=x').
    This removes incoming edges to X and fixes its value.

  STEP 3 - PREDICTION:
    Compute Y in the modified SCM using the abducted noise U.
    This gives Y_{X=x'} - the counterfactual outcome.

'But for' causation holds if Y_{X=x'} != Y_{X=x_actual}.
That is: had the cause been different, the outcome would have been different.
""")


if __name__ == "__main__":
    main()
