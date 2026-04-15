"""
Education -> Career -> Wellbeing (7-node SCM)

Causal Graph:
    SES ──────────────────────────────┐
     │                                │
     v                                v
  Education ──> Skill ──────> Income ──> Wellbeing
                  │              │            ^
                  │              │            │
               Health ──────────┘         JobSat
                  │                          ^
                  └──────────────────────────┘
                                      Skill ─┘

Full structure:
  SES       -> Education, Income (direct)
  Health    -> Skill, Wellbeing (direct)
  Education -> Skill, Income (direct)
  Skill     -> Income, JobSat
  Income    -> Wellbeing
  JobSat    -> Wellbeing

Confounding: SES confounds Education -> Income path (backdoor via SES)
Mediation:   Education -> Skill -> Income -> Wellbeing (full mediation path)

True causal effect of Education on Wellbeing (analytical):
  Path 1: Edu -> Skill -> Income -> Wellbeing     = 0.5*0.7*0.5 = 0.175
  Path 2: Edu -> Skill -> JobSat -> Wellbeing     = 0.5*0.6*0.4 = 0.120
  Path 3: Edu -> Income -> Wellbeing (direct)     = 0.3*0.5     = 0.150
  Total ATE = 0.445

Reference: Inspired by Mincer earnings equation & Grossman health capital model
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from causality.core.dag import DAG
from causality.core.scm import SCM, StructuralEquation, GaussianNoise
from causality.core.do_calculus import DoCalculus
from causality.core.counterfactual import ButForTest, CounterfactualEngine
from causality.inference.estimators import ATEEstimator, CATEEstimator
from causality.inference.identification import CausalIdentification


# -----------------------------------------------------------------------
# Build the SCM
# -----------------------------------------------------------------------

def build_education_scm() -> SCM:
    """
    7-variable SCM for education, career, and wellbeing.

    Variables
    ---------
    SES       : Socioeconomic status (continuous, exogenous)
    Health    : Baseline health score (continuous, exogenous)
    Education : Years of education (continuous)
    Skill     : Job skill level (continuous)
    Income    : Annual income, standardized (continuous)
    JobSat    : Job satisfaction score (continuous)
    Wellbeing : Life wellbeing score — the outcome (continuous)
    """
    eq_ses = StructuralEquation(
        variable="SES",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0.0, 1.0),
    )
    eq_health = StructuralEquation(
        variable="Health",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0.0, 1.0),
    )
    eq_education = StructuralEquation(
        variable="Education",
        parents=["SES"],
        # SES improves access to education
        function=lambda pa, u: 0.6 * pa["SES"] + u,
        noise_dist=GaussianNoise(0.0, 0.8),
    )
    eq_skill = StructuralEquation(
        variable="Skill",
        parents=["Education", "Health"],
        # Education and health both build skills
        function=lambda pa, u: 0.5 * pa["Education"] + 0.3 * pa["Health"] + u,
        noise_dist=GaussianNoise(0.0, 0.5),
    )
    eq_income = StructuralEquation(
        variable="Income",
        parents=["Skill", "Education", "SES"],
        # Skill is main driver; direct SES path (wealth, connections)
        function=lambda pa, u: 0.7 * pa["Skill"] + 0.3 * pa["Education"] + 0.4 * pa["SES"] + u,
        noise_dist=GaussianNoise(0.0, 0.5),
    )
    eq_jobsat = StructuralEquation(
        variable="JobSat",
        parents=["Skill", "Income"],
        # Skill use brings satisfaction; extreme income pressure can reduce it
        function=lambda pa, u: 0.6 * pa["Skill"] - 0.15 * pa["Income"] + u,
        noise_dist=GaussianNoise(0.0, 0.4),
    )
    eq_wellbeing = StructuralEquation(
        variable="Wellbeing",
        parents=["Income", "JobSat", "Health"],
        function=lambda pa, u: 0.5 * pa["Income"] + 0.4 * pa["JobSat"] + 0.3 * pa["Health"] + u,
        noise_dist=GaussianNoise(0.0, 0.3),
    )
    return SCM([eq_ses, eq_health, eq_education, eq_skill, eq_income, eq_jobsat, eq_wellbeing])


# -----------------------------------------------------------------------
# Known DAG (no Genetics / unobserved)
# -----------------------------------------------------------------------

def build_education_dag() -> DAG:
    return DAG(
        nodes=["SES", "Health", "Education", "Skill", "Income", "JobSat", "Wellbeing"],
        edges=[
            ("SES",       "Education"),
            ("SES",       "Income"),
            ("Health",    "Skill"),
            ("Health",    "Wellbeing"),
            ("Education", "Skill"),
            ("Education", "Income"),
            ("Skill",     "Income"),
            ("Skill",     "JobSat"),
            ("Income",    "Wellbeing"),
            ("JobSat",    "Wellbeing"),
        ],
    )


# -----------------------------------------------------------------------
# Main demo
# -----------------------------------------------------------------------

def main():
    print("=" * 65)
    print(" CAUSALITY DEMO: Education -> Career -> Wellbeing (7 nodes)")
    print("=" * 65)

    scm = build_education_scm()
    dag = build_education_dag()
    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    print("\n[1] SCM Structure:")
    print(scm.summary())

    print("\n    DAG edges:")
    for src, tgt in dag.edges:
        print(f"      {src} -> {tgt}")

    # ------------------------------------------------------------------
    print("\n[2] Sampling 5,000 observations from P(V)...")
    samples = scm.sample(n=5000, rng=rng)
    data = pd.DataFrame(samples)
    print(data.describe().round(3).to_string())

    # ------------------------------------------------------------------
    print("\n[3] Causal Identification: Education -> Wellbeing")
    ident = CausalIdentification(dag)
    result = ident.identify("Education", "Wellbeing")
    print(f"   Method    : {result.method}")
    print(f"   Identified: {result.identified}")
    print(f"   Adj. set  : {result.adjustment_set}")
    print(f"   Formula   : {result.formula}")

    # ------------------------------------------------------------------
    print("\n[4] True ATE via SCM do-operator:")
    # E[Wellbeing | do(Education=1)] - E[Wellbeing | do(Education=0)]
    true_ate = scm.ate(
        "Education", "Wellbeing",
        treatment_val=1.0, control_val=0.0,
        n_samples=50_000, rng=rng,
    )
    analytical_ate = 0.445
    print(f"   True ATE (MC)       = {true_ate:.4f}")
    print(f"   Analytical estimate = {analytical_ate:.4f}")
    print(f"   (Path1 0.175 + Path2 0.120 + Path3 0.150 = 0.445)")

    # ------------------------------------------------------------------
    print("\n[5] Estimated ATE from observational data (Doubly Robust):")
    adj_vars = sorted(result.adjustment_set) if result.adjustment_set else []
    estimator = ATEEstimator(method="doubly_robust", dag=dag)
    est_result = estimator.fit_predict(
        data, treatment="Education", outcome="Wellbeing",
        covariates=adj_vars, n_bootstrap=200
    )
    print(f"   DR ATE = {est_result['ate']:.4f} +/- {est_result['se']:.4f}")
    print(f"   95% CI = [{est_result['ci_lower']:.4f}, {est_result['ci_upper']:.4f}]")
    print(f"   True   = {true_ate:.4f} | Bias = {abs(est_result['ate'] - true_ate):.4f}")

    # ------------------------------------------------------------------
    print("\n[6] Conditional ATE (T-learner): Heterogeneous effects by SES")
    cate = CATEEstimator(learner="T")
    cate.fit(data, "Education", "Wellbeing", ["SES", "Health", "Skill", "Income"])
    cate_by_ses = []
    for ses_val in [-1.5, -0.5, 0.5, 1.5]:
        test_df = pd.DataFrame({
            "SES": [ses_val], "Health": [0.0],
            "Skill": [0.0], "Income": [0.0],
        })
        tau = cate.predict(test_df, ["SES", "Health", "Skill", "Income"])[0]
        cate_by_ses.append((ses_val, tau))
    print("   SES level  |  CATE(Education -> Wellbeing)")
    for ses, tau in cate_by_ses:
        print(f"   SES={ses:+.1f}  |  tau = {tau:+.4f}")

    # ------------------------------------------------------------------
    print("\n[7] d-Separation checks:")
    checks = [
        ({"Education"}, {"Wellbeing"}, set()),
        ({"Education"}, {"Wellbeing"}, {"Skill", "Income", "JobSat"}),
        ({"SES"},       {"Wellbeing"}, {"Education", "Income"}),
        ({"Health"},    {"Income"},    {"Skill"}),
    ]
    for x, y, z in checks:
        sep = dag.d_separated(x, y, z)
        x_str = next(iter(x))
        y_str = next(iter(y))
        z_str = "{" + ", ".join(sorted(z)) + "}" if z else "{}"
        sym = "_|_" if sep else "dep"
        print(f"   {x_str} {sym} {y_str} | {z_str}  ->  {'INDEPENDENT' if sep else 'DEPENDENT'}")

    # ------------------------------------------------------------------
    print("\n[8] 'But For' Test:")
    print("   Question: 'But for Alice's education (=4 yrs), would she")
    print("              have achieved her current wellbeing (=3.2)?'")
    bf_test = ButForTest(scm)
    alice = {
        "SES":       1.0,
        "Health":    0.8,
        "Education": 4.0,    # Highly educated
        "Skill":     3.1,
        "Income":    3.8,
        "JobSat":    1.5,
        "Wellbeing": 3.2,
    }
    result_bf = bf_test.test(
        cause_variable="Education",
        outcome_variable="Wellbeing",
        factual_observations=alice,
        counterfactual_cause_value=0.0,  # Had she NOT been educated
    )
    print(result_bf)

    # ------------------------------------------------------------------
    print("\n[9] Counterfactual: What if Alice's SES had been lower?")
    engine = CounterfactualEngine(scm)
    cf = engine.query(
        observations=alice,
        interventions={"SES": -1.5},   # Low SES counterfactual
        outcome="Wellbeing",
    )
    print(cf)

    # ------------------------------------------------------------------
    print("\n[10] Interventional distributions (policy analysis):")
    for edu_level in [0.0, 1.0, 2.0, 3.0, 4.0]:
        e_wb = scm.interventional_mean(
            "Wellbeing", {"Education": edu_level}, n_samples=20_000, rng=rng
        )
        bar = "#" * int(max(0, e_wb + 2) * 5)
        print(f"   E[Wellbeing|do(Education={edu_level:.0f})] = {e_wb:+.4f}  {bar}")


if __name__ == "__main__":
    main()
