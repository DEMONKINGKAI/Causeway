"""
Multimodal Causal Inference Example.

Demonstrates how to:
  1. Encode multiple data modalities (tabular + text + time series)
  2. Fuse them into a unified causal feature vector
  3. Use the fused features as adjustment covariates in causal estimation

Scenario: Medical treatment effectiveness study
  - Tabular: patient demographics (age, BMI, blood pressure)
  - Text: clinical notes describing patient condition
  - Time series: pre-treatment vital sign trajectories
  - Treatment: received new drug (binary)
  - Outcome: 30-day recovery score (continuous)
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from causality.multimodal.tabular import TabularEncoder
from causality.multimodal.text import TextEncoder
from causality.multimodal.timeseries import TimeSeriesEncoder
from causality.multimodal.fusion import MultimodalFusion
from causality.core.dag import DAG
from causality.inference.estimators import ATEEstimator


def generate_synthetic_data(n: int = 500, seed: int = 42) -> dict:
    """Generate synthetic multimodal medical data."""
    rng = np.random.default_rng(seed)

    # True causal structure:
    # Severity -> Treatment, Severity -> Outcome, Treatment -> Outcome

    # Hidden confounder: disease severity (0=mild, 1=severe)
    severity = rng.binomial(1, 0.4, n)

    # Tabular features (observable proxies for severity)
    age = rng.normal(50 + 10 * severity, 10)
    bmi = rng.normal(25 + 3 * severity, 5)
    blood_pressure = rng.normal(120 + 20 * severity, 15)
    cholesterol = rng.normal(200 + 30 * severity, 40)

    tabular_data = pd.DataFrame({
        "age": age,
        "bmi": bmi,
        "blood_pressure": blood_pressure,
        "cholesterol": cholesterol,
        "severity_score": severity * rng.normal(1, 0.1, n),  # noisy severity proxy
    })

    # Text: clinical notes (simple synthetic)
    condition_words = {
        0: ["mild symptoms", "stable condition", "low risk", "routine care", "minor complaints"],
        1: ["severe symptoms", "critical condition", "high risk", "urgent care", "major complications"],
    }
    texts = [
        f"Patient presents with {rng.choice(condition_words[s])}. "
        f"Blood pressure {'elevated' if bp > 130 else 'normal'}. "
        f"Recommend {'aggressive' if s == 1 else 'standard'} treatment."
        for s, bp in zip(severity, blood_pressure)
    ]

    # Time series: pre-treatment heart rate trajectory (7 days)
    time_series = []
    for sev in severity:
        baseline_hr = 70 + 15 * sev
        trend = rng.uniform(0.1 * sev, 0.5 * sev)  # Severity worsens over time
        ts = baseline_hr + trend * np.arange(7) + rng.normal(0, 3, 7)
        time_series.append(ts)

    # Treatment assignment (confounded by severity)
    treatment_prob = 0.3 + 0.4 * severity  # Sicker patients more likely treated
    treatment = rng.binomial(1, treatment_prob)

    # Outcome: recovery score (treatment helps, but severity hurts)
    true_ate = 15.0  # Treatment causes +15 recovery points
    outcome = (
        60
        - 20 * severity          # Severity reduces baseline
        + true_ate * treatment   # Treatment effect
        + rng.normal(0, 5, n)    # Noise
    )

    return {
        "tabular": tabular_data,
        "texts": texts,
        "time_series": time_series,
        "treatment": treatment,
        "outcome": outcome,
        "severity": severity,
        "true_ate": true_ate,
    }


def main():
    print("=" * 60)
    print("MULTIMODAL CAUSAL INFERENCE DEMO")
    print("Scenario: Medical Treatment Effectiveness")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Generate multimodal data
    # ----------------------------------------------------------------
    print("\n[1] Generating synthetic multimodal medical data...")
    data = generate_synthetic_data(n=600)
    print(f"   Patients: 600")
    print(f"   Treatment rate: {data['treatment'].mean():.1%}")
    print(f"   True ATE: {data['true_ate']:.1f} recovery points")

    # ----------------------------------------------------------------
    # 2. Encode each modality
    # ----------------------------------------------------------------
    print("\n[2] Encoding modalities...")

    # Tabular encoder
    tab_encoder = TabularEncoder(embedding_dim=8)
    tab_encoder.fit(data["tabular"])
    print(f"   Tabular encoder: {data['tabular'].shape[1]} features → {tab_encoder.embedding_dim}D")

    # Text encoder (TF-IDF + SVD, no GPU needed)
    text_encoder = TextEncoder(method="tfidf_svd", embedding_dim=16)
    text_encoder.fit(data["texts"])
    print(f"   Text encoder: {len(data['texts'])} notes → {text_encoder.embedding_dim}D")

    # Time series encoder
    ts_encoder = TimeSeriesEncoder(method="statistical", embedding_dim=8)
    ts_encoder.fit(data["time_series"])
    print(f"   Time series encoder: 7-step HR series → {ts_encoder.embedding_dim}D")

    # ----------------------------------------------------------------
    # 3. Multimodal fusion
    # ----------------------------------------------------------------
    print("\n[3] Fusing modalities (concatenation)...")

    fusion = MultimodalFusion(
        encoders={
            "tabular": tab_encoder,
            "text": text_encoder,
            "timeseries": ts_encoder,
        },
        fusion_method="concat",
        output_dim=20,  # Compress to 20D for causal analysis
    )

    fusion.fit({
        "tabular": data["tabular"],
        "text": data["texts"],
        "timeseries": data["time_series"],
    })

    fused_features = fusion.to_dataframe({
        "tabular": data["tabular"],
        "text": data["texts"],
        "timeseries": data["time_series"],
    })

    print(f"   Fused embedding: {fused_features.shape[1]}D")
    print(f"   Shape: {fused_features.shape}")

    # ----------------------------------------------------------------
    # 4. Build causal analysis dataset
    # ----------------------------------------------------------------
    print("\n[4] Building causal dataset with multimodal covariates...")

    causal_data = fused_features.copy()
    causal_data["treatment"] = data["treatment"]
    causal_data["outcome"] = data["outcome"]

    covariate_cols = fused_features.columns.tolist()
    print(f"   Covariates: {len(covariate_cols)} multimodal features")

    # ----------------------------------------------------------------
    # 5. Naive estimate (confounded)
    # ----------------------------------------------------------------
    print("\n[5] Naive (biased) ATE estimate:")
    naive_ate = (
        causal_data[causal_data["treatment"] == 1]["outcome"].mean()
        - causal_data[causal_data["treatment"] == 0]["outcome"].mean()
    )
    print(f"   Naive ATE = {naive_ate:.2f}  (biased, true = {data['true_ate']:.1f})")

    # ----------------------------------------------------------------
    # 6. Doubly Robust ATE with multimodal covariates
    # ----------------------------------------------------------------
    print("\n[6] Doubly Robust ATE with multimodal adjustment:")
    estimator = ATEEstimator(method="doubly_robust")
    result = estimator.fit_predict(
        causal_data,
        treatment="treatment",
        outcome="outcome",
        covariates=covariate_cols,
        n_bootstrap=100,
    )
    print(f"   DR ATE = {result['ate']:.2f} ± {result['se']:.2f}")
    print(f"   95% CI = [{result['ci_lower']:.2f}, {result['ci_upper']:.2f}]")
    print(f"   True ATE = {data['true_ate']:.1f}")
    print(f"   Bias = {abs(result['ate'] - data['true_ate']):.2f}")

    # ----------------------------------------------------------------
    # 7. Comparison: tabular only vs multimodal
    # ----------------------------------------------------------------
    print("\n[7] Comparing adjustment strategies:")
    estimator_tab = ATEEstimator(method="doubly_robust")
    tab_only_data = data["tabular"].copy()
    tab_only_data["treatment"] = data["treatment"]
    tab_only_data["outcome"] = data["outcome"]

    result_tab = estimator_tab.fit_predict(
        tab_only_data,
        treatment="treatment",
        outcome="outcome",
        covariates=list(data["tabular"].columns),
        n_bootstrap=50,
    )

    print(f"   Tabular-only ATE:    {result_tab['ate']:.2f} (bias: {abs(result_tab['ate'] - data['true_ate']):.2f})")
    print(f"   Multimodal ATE:      {result['ate']:.2f} (bias: {abs(result['ate'] - data['true_ate']):.2f})")
    print(f"   True ATE:            {data['true_ate']:.1f}")
    print("\n   Multimodal features capture text and temporal signals,")
    print("   reducing confounding bias vs. tabular-only adjustment.")


if __name__ == "__main__":
    main()
