"""
End-to-end Causal Pipeline.

Orchestrates the full causal analysis workflow:

  1. DISCOVERY  — Learn causal structure from data
                  (PC, NOTEARS, LiNGAM, or user-provided DAG)

  2. IDENTIFICATION — Determine if and how causal effects can be estimated
                      (backdoor, frontdoor, IV, do-calculus)

  3. ESTIMATION — Quantify causal effects
                  (ATE, CATE, doubly-robust, IPW)

  4. COUNTERFACTUALS — Answer "what if" and "but for" queries
                       (Abduction-Action-Prediction via SCM)

Supports multimodal inputs: tabular, text, image, time series.

Usage
-----
>>> pipeline = CausalPipeline(discovery_method="pc")
>>> pipeline.fit(data, treatment="T", outcome="Y")
>>> print(pipeline.identification_result_)
>>> print(pipeline.ate_)
>>> result = pipeline.but_for_test("T", "Y", observations, counterfactual_T=0)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from causality.core.dag import DAG
from causality.core.do_calculus import DoCalculus, IdentificationResult
from causality.core.counterfactual import ButForTest, ButForResult, CounterfactualEngine
from causality.inference.identification import CausalIdentification
from causality.inference.estimators import ATEEstimator, CATEEstimator
from causality.inference.iv import InstrumentalVariables


@dataclass
class PipelineResult:
    """Complete results from a causal pipeline run."""
    treatment: str
    outcome: str
    identification: IdentificationResult
    ate: Optional[float] = None
    ate_se: Optional[float] = None
    ate_ci: Optional[Tuple[float, float]] = None
    dag: Optional[DAG] = None
    discovery_method: str = ""
    estimation_method: str = ""
    notes: List[str] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            "=" * 60,
            f"Causal Pipeline Result: {self.treatment} -> {self.outcome}",
            "=" * 60,
            f"Discovery:      {self.discovery_method}",
            f"Identification: {self.identification.method} - {'IDENTIFIED' if self.identification.identified else 'NOT IDENTIFIED'}",
            f"Formula:        {self.identification.formula or 'N/A'}",
        ]
        if self.ate is not None:
            lines += [
                f"\nEstimation ({self.estimation_method}):",
                f"  ATE:  {self.ate:+.4f}",
                f"  SE:   {self.ate_se:.4f}" if self.ate_se else "  SE: N/A",
                f"  95% CI: [{self.ate_ci[0]:+.4f}, {self.ate_ci[1]:+.4f}]" if self.ate_ci else "  95% CI: N/A",
            ]
        if self.notes:
            lines += ["", "Notes:"] + [f"  - {n}" for n in self.notes]
        lines.append("=" * 60)
        return "\n".join(lines)


class CausalPipeline:
    """
    End-to-end causal inference pipeline.

    Parameters
    ----------
    dag : DAG, optional
        Pre-specified causal DAG. If None, discovered from data.
    discovery_method : str
        Method for causal discovery if dag not provided:
        'pc', 'notears', 'lingam'.
    estimation_method : str
        Method for ATE estimation: 'doubly_robust', 'regression', 'ipw'.
    alpha : float
        Significance level for discovery tests.
    """

    def __init__(
        self,
        dag: Optional[DAG] = None,
        discovery_method: str = "pc",
        estimation_method: str = "doubly_robust",
        alpha: float = 0.05,
        multimodal_fusion=None,
    ):
        self.dag = dag
        self.discovery_method = discovery_method
        self.estimation_method = estimation_method
        self.alpha = alpha
        self.multimodal_fusion = multimodal_fusion

        self.identification_result_: Optional[IdentificationResult] = None
        self.ate_: Optional[float] = None
        self.ate_result_: Optional[Dict] = None
        self._data: Optional[pd.DataFrame] = None
        self._treatment: Optional[str] = None
        self._outcome: Optional[str] = None
        self._scm: Optional[Any] = None

    # ------------------------------------------------------------------
    # Step 1: Discovery
    # ------------------------------------------------------------------

    def discover(self, data: pd.DataFrame) -> DAG:
        """
        Learn causal graph from data using the specified discovery method.

        Parameters
        ----------
        data : pd.DataFrame
            Observational data.

        Returns
        -------
        DAG : Learned causal structure.
        """
        method = self.discovery_method.lower()

        if method == "pc":
            from causality.discovery.pc import PCAlgorithm
            discoverer = PCAlgorithm(alpha=self.alpha)
        elif method == "notears":
            from causality.discovery.notears import NOTEARS
            discoverer = NOTEARS()
        elif method == "lingam":
            from causality.discovery.lingam import LiNGAM
            discoverer = LiNGAM()
        else:
            raise ValueError(f"Unknown discovery method: {method}")

        self.dag = discoverer.fit(data)
        return self.dag

    # ------------------------------------------------------------------
    # Step 2: Identification
    # ------------------------------------------------------------------

    def identify(self, treatment: str, outcome: str) -> IdentificationResult:
        """Identify the causal effect using do-calculus."""
        if self.dag is None:
            raise RuntimeError("DAG not set. Run discover() or provide a DAG.")

        identifier = CausalIdentification(self.dag)
        self.identification_result_ = identifier.identify(treatment, outcome)
        return self.identification_result_

    # ------------------------------------------------------------------
    # Step 3: Estimation
    # ------------------------------------------------------------------

    def estimate_ate(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: Optional[List[str]] = None,
        instrument: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Estimate Average Treatment Effect.

        Parameters
        ----------
        data : pd.DataFrame
        treatment : str
        outcome : str
        covariates : list of str, optional
            Adjustment covariates. Auto-selected from identification if None.
        instrument : str, optional
            Instrumental variable (for IV estimation if confounding is unresolved).

        Returns
        -------
        dict with ATE, SE, CI, and method.
        """
        if self.identification_result_ is None:
            self.identify(treatment, outcome)

        id_result = self.identification_result_

        # Determine covariates from identification
        if covariates is None and id_result.adjustment_set is not None:
            covariates = sorted(id_result.adjustment_set)

        # Select estimation strategy
        if not id_result.identified and instrument is not None:
            # Use IV
            iv = InstrumentalVariables(method="2sls")
            result = iv.fit_predict(data, instrument, treatment, outcome, covariates)
            result["strategy"] = "instrumental_variables"
        elif id_result.method == "frontdoor":
            # Frontdoor adjustment
            dc = DoCalculus(self.dag)
            ate_val = dc.frontdoor_adjustment(data, treatment, outcome, id_result.adjustment_set)
            result = {
                "ate": ate_val,
                "se": None,
                "ci_lower": None,
                "ci_upper": None,
                "method": "frontdoor",
                "strategy": "frontdoor_adjustment",
            }
        else:
            # Regression / IPW / Doubly Robust
            estimator = ATEEstimator(
                method=self.estimation_method,
                dag=self.dag,
            )
            result = estimator.fit_predict(data, treatment, outcome, covariates)
            result["strategy"] = self.estimation_method

        self.ate_ = result.get("ate")
        self.ate_result_ = result
        return result

    # ------------------------------------------------------------------
    # Step 4: CATE
    # ------------------------------------------------------------------

    def estimate_cate(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: List[str],
        learner: str = "T",
    ) -> CATEEstimator:
        """Fit a CATE model for heterogeneous treatment effects."""
        cate_estimator = CATEEstimator(learner=learner)
        cate_estimator.fit(data, treatment, outcome, covariates)
        return cate_estimator

    # ------------------------------------------------------------------
    # Step 5: Counterfactuals and 'But For' Test
    # ------------------------------------------------------------------

    def build_scm(
        self,
        structural_equations,
    ) -> "CausalPipeline":
        """
        Attach an SCM to the pipeline for counterfactual reasoning.

        Parameters
        ----------
        structural_equations : list of StructuralEquation
            The structural equations defining the SCM.
        """
        from causality.core.scm import SCM
        self._scm = SCM(structural_equations)
        return self

    def counterfactual_query(
        self,
        observations: Dict[str, float],
        interventions: Dict[str, float],
        outcome: str,
    ):
        """
        Answer a counterfactual query using the attached SCM.

        E.g.: "What would Y have been if X had been 0, given what we observed?"
        """
        if self._scm is None:
            raise RuntimeError(
                "No SCM attached. Call build_scm() with structural equations first."
            )
        engine = CounterfactualEngine(self._scm)
        return engine.query(observations, interventions, outcome)

    def but_for_test(
        self,
        cause_variable: str,
        outcome_variable: str,
        factual_observations: Dict[str, float],
        counterfactual_cause_value: float = 0.0,
    ) -> ButForResult:
        """
        Run the 'but for' causation test.

        Asks: "But for [cause], would [outcome] have occurred?"

        Parameters
        ----------
        cause_variable : str
        outcome_variable : str
        factual_observations : dict
            {variable: observed_value} for the specific unit/individual.
        counterfactual_cause_value : float
            The alternative value of the cause (typically 0 if factual is 1).
        """
        if self._scm is None:
            raise RuntimeError(
                "No SCM attached. Call build_scm() with structural equations first."
            )
        bf_test = ButForTest(self._scm)
        return bf_test.test(
            cause_variable=cause_variable,
            outcome_variable=outcome_variable,
            factual_observations=factual_observations,
            counterfactual_cause_value=counterfactual_cause_value,
        )

    # ------------------------------------------------------------------
    # Full pipeline: fit
    # ------------------------------------------------------------------

    def fit(
        self,
        data: pd.DataFrame,
        treatment: str,
        outcome: str,
        covariates: Optional[List[str]] = None,
        instrument: Optional[str] = None,
        discover: bool = True,
        estimate: bool = True,
    ) -> PipelineResult:
        """
        Run the full causal pipeline: Discover → Identify → Estimate.

        Parameters
        ----------
        data : pd.DataFrame
        treatment : str
        outcome : str
        covariates : list of str, optional
        instrument : str, optional
        discover : bool
            If True and no DAG provided, discover causal structure.
        estimate : bool
            If True, estimate ATE after identification.

        Returns
        -------
        PipelineResult
        """
        self._data = data
        self._treatment = treatment
        self._outcome = outcome
        notes = []

        # Step 1: Discovery
        if self.dag is None:
            if discover:
                print(f"[Step 1] Discovering causal structure with {self.discovery_method}...")
                self.discover(data)
                notes.append(f"Causal structure learned via {self.discovery_method}.")
            else:
                raise ValueError("No DAG provided and discover=False.")
        else:
            notes.append("Using pre-specified causal DAG.")

        # Step 2: Identification
        print(f"[Step 2] Identifying causal effect: {treatment} → {outcome}...")
        id_result = self.identify(treatment, outcome)
        print(f"         Method: {id_result.method} | Identified: {id_result.identified}")

        # Step 3: Estimation
        ate_result = None
        if estimate:
            print(f"[Step 3] Estimating ATE with {self.estimation_method}...")
            try:
                ate_result = self.estimate_ate(data, treatment, outcome, covariates, instrument)
                print(f"         ATE = {ate_result['ate']:+.4f}")
            except Exception as e:
                notes.append(f"Estimation failed: {e}")

        return PipelineResult(
            treatment=treatment,
            outcome=outcome,
            identification=id_result,
            ate=ate_result.get("ate") if ate_result else None,
            ate_se=ate_result.get("se") if ate_result else None,
            ate_ci=(
                (ate_result.get("ci_lower"), ate_result.get("ci_upper"))
                if ate_result and ate_result.get("ci_lower") is not None
                else None
            ),
            dag=self.dag,
            discovery_method=self.discovery_method,
            estimation_method=self.estimation_method,
            notes=notes,
        )

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------

    def plot_dag(self, title: str = "Causal DAG") -> None:
        """Plot the causal DAG."""
        if self.dag is None:
            raise RuntimeError("No DAG available. Run discover() first.")
        self.dag.draw(title=title)
        try:
            import matplotlib.pyplot as plt
            plt.tight_layout()
            plt.show()
        except ImportError:
            pass

    def __repr__(self) -> str:
        return (
            f"CausalPipeline("
            f"discovery={self.discovery_method}, "
            f"estimation={self.estimation_method}, "
            f"dag={'set' if self.dag else 'none'})"
        )
