"""
Causality: Multimodal Causal Inference

Implements:
- Structural Causal Models (SCMs)
- Pearl's do-calculus (3 rules)
- 'But for' counterfactual reasoning
- Causal discovery (PC, NOTEARS, LiNGAM)
- Multimodal causal encoders
- End-to-end causal pipeline
"""

from causality.core.dag import DAG
from causality.core.scm import SCM, StructuralEquation
from causality.core.do_calculus import DoCalculus
from causality.core.counterfactual import CounterfactualEngine, ButForTest
from causality.pipeline import CausalPipeline

__all__ = [
    "DAG",
    "SCM",
    "StructuralEquation",
    "DoCalculus",
    "CounterfactualEngine",
    "ButForTest",
    "CausalPipeline",
]
