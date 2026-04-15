"""
Classic Causal Inference Example: Smoking → Cancer

This example demonstrates the full causal pipeline on the classic
smoking-cancer problem with a hidden confounder (tar deposits).

Causal Graph:
    Smoking → Tar → Cancer
    (Smoking → Cancer is mediated by Tar deposits)

This illustrates the Frontdoor Criterion, where:
  - There is unobserved confounding (genetics affects both smoking and cancer)
  - But Tar is an observed mediator
  - Frontdoor adjustment identifies the causal effect without observing genetics

Also demonstrates:
  - do-calculus identification
  - 'But for' counterfactual reasoning
  - Probability of Necessity and Sufficiency
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from causality.core.dag import DAG
from causality.core.scm import SCM, StructuralEquation, GaussianNoise, BernoulliNoise
from causality.core.do_calculus import DoCalculus
from causality.core.counterfactual import ButForTest, CounterfactualEngine


def create_scm() -> SCM:
    """
    Create the smoking-cancer SCM.

    Structural equations:
      Genetics (U)  = Bernoulli(0.3)          [unobserved confounder]
      Smoking (S)   = Bernoulli(0.3 + 0.4*U)  [genetics predisposes smoking]
      Tar (T)       = 0.8*S + noise            [smoking causes tar]
      Cancer (C)    = 0.6*T + 0.5*U + noise    [tar and genetics cause cancer]
    """
    eq_genetics = StructuralEquation(
        variable="Genetics",
        parents=[],
        function=lambda pa, u: float(u > 0.7),  # Bernoulli-like via threshold
        noise_dist=GaussianNoise(0, 1),
    )

    eq_smoking = StructuralEquation(
        variable="Smoking",
        parents=["Genetics"],
        function=lambda pa, u: float((0.3 + 0.4 * pa["Genetics"] + u) > 0.5),
        noise_dist=GaussianNoise(0, 0.3),
    )

    eq_tar = StructuralEquation(
        variable="Tar",
        parents=["Smoking"],
        function=lambda pa, u: 0.8 * pa["Smoking"] + max(0, u),
        noise_dist=GaussianNoise(0, 0.1),
    )

    eq_cancer = StructuralEquation(
        variable="Cancer",
        parents=["Tar", "Genetics"],
        function=lambda pa, u: float((0.6 * pa["Tar"] + 0.5 * pa["Genetics"] + u) > 0.8),
        noise_dist=GaussianNoise(0, 0.3),
    )

    return SCM([eq_genetics, eq_smoking, eq_tar, eq_cancer])


def main():
    print("=" * 60)
    print("CAUSALITY DEMO: Smoking -> Tar -> Cancer")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Create SCM and sample observational data
    # ----------------------------------------------------------------
    print("\n[1] Creating SCM and sampling data...")
    scm = create_scm()
    print(scm.summary())

    rng = np.random.default_rng(42)
    data_dict = scm.sample(n=5000, rng=rng)
    data = pd.DataFrame(data_dict)

    print(f"\nObservational data shape: {data.shape}")
    print(data[["Smoking", "Tar", "Cancer", "Genetics"]].describe().round(3))

    # ----------------------------------------------------------------
    # 2. Naive (biased) estimate
    # ----------------------------------------------------------------
    print("\n[2] Naive Estimate (ignoring confounding):")
    naive_ate = data[data["Smoking"] == 1]["Cancer"].mean() - data[data["Smoking"] == 0]["Cancer"].mean()
    print(f"   Naive E[Cancer|Smoking=1] - E[Cancer|Smoking=0] = {naive_ate:.4f}")
    print("   (BIASED - confounded by Genetics)")

    # ----------------------------------------------------------------
    # 3. True causal effect via SCM do-operator
    # ----------------------------------------------------------------
    print("\n[3] True Causal Effect via do-operator:")
    true_ate = scm.ate("Smoking", "Cancer", treatment_val=1.0, control_val=0.0, n_samples=50000, rng=rng)
    print(f"   True ATE = E[Cancer|do(Smoking=1)] - E[Cancer|do(Smoking=0)] = {true_ate:.4f}")

    # ----------------------------------------------------------------
    # 4. do-calculus: DAG-based identification
    # ----------------------------------------------------------------
    print("\n[4] do-Calculus Identification (on observed variables):")

    # DAG without Genetics (unobserved)
    observed_dag = DAG(
        nodes=["Smoking", "Tar", "Cancer"],
        edges=[("Smoking", "Tar"), ("Tar", "Cancer")],
    )

    dc = DoCalculus(observed_dag)
    id_result = dc.identify("Smoking", "Cancer")
    print(f"   Identification method: {id_result.method}")
    print(f"   Formula: {id_result.formula}")
    print(f"   Message: {id_result.message}")

    # Check do-calculus rules
    print("\n   Do-Calculus Rule Checks:")
    y, x, z, w = {"Cancer"}, {"Smoking"}, {"Tar"}, set()
    print(f"   Rule 1 (remove Tar from observations): {dc.rule1_applicable(y, x, z, w)}")
    print(f"   Rule 2 (do(Tar) -> observe Tar):       {dc.rule2_applicable(y, x, z, w)}")

    # ----------------------------------------------------------------
    # 5. 'But For' Test
    # ----------------------------------------------------------------
    print("\n[5] 'But For' Causation Test:")
    print("   Scenario: A specific person (Alice) smokes and gets cancer.")
    print("   Question: 'But for Alice's smoking, would she have gotten cancer?'")

    bf_test = ButForTest(scm)

    alice = {
        "Genetics": 0.0,   # No genetic predisposition
        "Smoking": 1.0,    # Alice smokes
        "Tar": 0.85,       # High tar accumulation
        "Cancer": 1.0,     # Alice has cancer
    }

    result = bf_test.test(
        cause_variable="Smoking",
        outcome_variable="Cancer",
        factual_observations=alice,
        counterfactual_cause_value=0.0,  # Had she not smoked
    )
    print(result)

    # ----------------------------------------------------------------
    # 6. Probability of Necessity (PN)
    # ----------------------------------------------------------------
    print("\n[6] Probability of Necessity and Sufficiency:")
    prob_result = bf_test.population_pn(
        treatment="Smoking",
        outcome="Cancer",
        n_samples=5000,
        treatment_val=1.0,
        control_val=0.0,
        rng=rng,
    )
    print(prob_result)

    # ----------------------------------------------------------------
    # 7. Interventional distribution
    # ----------------------------------------------------------------
    print("\n[7] Interventional Distributions:")
    e_cancer_do_smoke = scm.interventional_mean("Cancer", {"Smoking": 1.0}, n_samples=10000, rng=rng)
    e_cancer_do_no_smoke = scm.interventional_mean("Cancer", {"Smoking": 0.0}, n_samples=10000, rng=rng)
    print(f"   E[Cancer | do(Smoking=1)] = {e_cancer_do_smoke:.4f}")
    print(f"   E[Cancer | do(Smoking=0)] = {e_cancer_do_no_smoke:.4f}")
    print(f"   Interventional ATE        = {e_cancer_do_smoke - e_cancer_do_no_smoke:.4f}")


if __name__ == "__main__":
    main()
