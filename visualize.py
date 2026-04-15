"""
Launch the two-tab SCM Visualizer.

Tab 1 — Discover & Analyze
    Upload a CSV / image, or type a causal graph manually.
    Run PC / NOTEARS / LiNGAM causal discovery.
    Inspect identification results (backdoor / frontdoor / IV).

Tab 2 — Visualize & Intervene
    Interactive Cytoscape graph of any SCM.
    Click nodes to inspect structural equations.
    Apply do(X=v) interventions with specific numeric values.
    Query d-separation.
    Run 'But For' counterfactual tests.
    Sample live statistics with bar charts.

Usage
-----
    python visualize.py [model]

    model (optional):
        smoking     Genetics -> Smoking -> Tar -> Cancer (frontdoor, default)
        education   SES/Health -> Education -> Skill/Income -> Wellbeing (7 nodes)
        confounded  Confounder -> Treatment -> Outcome (backdoor)

    Then open http://localhost:8050 in your browser.
"""

import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from causality.core.scm import SCM, StructuralEquation, GaussianNoise
from causality.visualization import SCMVisualizer


# -----------------------------------------------------------------------
# Model builders
# -----------------------------------------------------------------------

def build_smoking_scm() -> SCM:
    """Genetics -> Smoking -> Tar -> Cancer  (classic front-door example)."""
    eq_genetics = StructuralEquation(
        variable="Genetics",
        parents=[],
        function=lambda pa, u: float(u > 0.7),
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


def build_education_scm() -> SCM:
    """
    7-node SCM: SES/Health -> Education -> Skill -> Income -> Wellbeing
                                               -> JobSat -> Wellbeing

    Demonstrates complex mediation, confounding (SES), and heterogeneous
    causal effects across socioeconomic strata.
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
        function=lambda pa, u: 0.6 * pa["SES"] + u,
        noise_dist=GaussianNoise(0.0, 0.8),
    )
    eq_skill = StructuralEquation(
        variable="Skill",
        parents=["Education", "Health"],
        function=lambda pa, u: 0.5 * pa["Education"] + 0.3 * pa["Health"] + u,
        noise_dist=GaussianNoise(0.0, 0.5),
    )
    eq_income = StructuralEquation(
        variable="Income",
        parents=["Skill", "Education", "SES"],
        function=lambda pa, u: 0.7 * pa["Skill"] + 0.3 * pa["Education"] + 0.4 * pa["SES"] + u,
        noise_dist=GaussianNoise(0.0, 0.5),
    )
    eq_jobsat = StructuralEquation(
        variable="JobSat",
        parents=["Skill", "Income"],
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


def build_confounded_scm() -> SCM:
    """Classic Confounder -> Treatment -> Outcome (backdoor criterion)."""
    eq_z = StructuralEquation(
        variable="Confounder",
        parents=[],
        function=lambda pa, u: u,
        noise_dist=GaussianNoise(0, 1),
    )
    eq_t = StructuralEquation(
        variable="Treatment",
        parents=["Confounder"],
        function=lambda pa, u: float((0.5 * pa["Confounder"] + u) > 0),
        noise_dist=GaussianNoise(0, 0.5),
    )
    eq_y = StructuralEquation(
        variable="Outcome",
        parents=["Treatment", "Confounder"],
        function=lambda pa, u: 2.0 * pa["Treatment"] + 0.8 * pa["Confounder"] + u,
        noise_dist=GaussianNoise(0, 0.5),
    )
    return SCM([eq_z, eq_t, eq_y])


# -----------------------------------------------------------------------
# Registry: key -> (display name, builder, treatment, outcome)
# -----------------------------------------------------------------------

MODELS = {
    "smoking": (
        "Smoking -> Tar -> Cancer  [Front-door / 4 nodes]",
        build_smoking_scm, "Smoking", "Cancer",
    ),
    "education": (
        "Education -> Career -> Wellbeing  [Backdoor+Mediation / 7 nodes]",
        build_education_scm, "Education", "Wellbeing",
    ),
    "confounded": (
        "Confounder -> Treatment -> Outcome  [Backdoor / 3 nodes]",
        build_confounded_scm, "Treatment", "Outcome",
    ),
}


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Causality Project  |  Two-Tab SCM Visualizer")
    print("=" * 60)
    print()
    print("Available built-in models:")
    for key, (name, _, _, _) in MODELS.items():
        print(f"  [{key}]  {name}")
    print()

    # Accept model as CLI arg OR interactive prompt
    if len(sys.argv) > 1 and sys.argv[1] in MODELS:
        choice = sys.argv[1]
        print(f"Using model from command line: {choice}")
    else:
        choice = (
            input("Choose model (default: smoking): ").strip().lower() or "smoking"
        )

    if choice not in MODELS:
        print(f"Unknown model '{choice}'. Falling back to 'smoking'.")
        choice = "smoking"

    name, builder, treatment, outcome = MODELS[choice]
    print(f"\nLoading: {name}")
    scm = builder()
    print(scm.summary())
    print()
    print("Starting Dash server...")
    print("Open your browser at  http://localhost:8050")
    print("(Press Ctrl+C to stop)")
    print()

    viz = SCMVisualizer(scm=scm, treatment=treatment, outcome=outcome)
    viz.run(port=8050)


if __name__ == "__main__":
    main()
