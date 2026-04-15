from setuptools import setup, find_packages

setup(
    name="causality",
    version="0.1.0",
    description="Multimodal causal inference with do-calculus and counterfactual reasoning",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "networkx>=3.1",
        "scikit-learn>=1.3.0",
        "torch>=2.0.0",
        "statsmodels>=0.14.0",
        "pgmpy>=0.1.21",
        "dowhy>=0.11",
        "tqdm>=4.65.0",
    ],
)
