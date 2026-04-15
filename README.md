# Causeway — Multimodal Causal Inference Framework

> **Causeway** is a complete Python framework for **structural causal modelling**, **causal discovery**, **counterfactual reasoning**, and **interactive graph visualization** — grounded in Pearl's do-calculus and the Potential Outcomes framework.
>
> *A structured path from raw data to true causes.*

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Quick Start](#2-quick-start)
3. [Pearl's Causal Hierarchy (Ladder of Causation)](#3-pearls-causal-hierarchy)
4. [Structural Causal Models (SCMs)](#4-structural-causal-models)
5. [Do-Calculus — Pearl's Three Rules](#5-do-calculus)
6. [Identification Strategies](#6-identification-strategies)
   - [Backdoor Criterion](#61-backdoor-criterion)
   - [Front-door Criterion](#62-front-door-criterion)
   - [Instrumental Variables](#63-instrumental-variables)
7. [Counterfactual Reasoning & "But For" Test](#7-counterfactual-reasoning)
8. [SCM Learning from Data](#8-scm-learning-from-data)
9. [Causal Discovery Algorithms](#9-causal-discovery-algorithms)
   - [PC Algorithm](#91-pc-algorithm)
   - [NOTEARS](#92-notears)
   - [DirectLiNGAM](#93-directlingam)
10. [Causal Effect Estimation](#10-causal-effect-estimation)
11. [Multimodal Causal Analysis](#11-multimodal-causal-analysis)
12. [Interactive Visualization App](#12-interactive-visualization-app)
    - [Tab 1 — Discover & Analyze](#121-tab-1--discover--analyze)
    - [Tab 2 — Visualize & Intervene](#122-tab-2--visualize--intervene)
    - [Image-to-DAG Extraction](#123-image-to-dag-extraction)
13. [Sample Datasets](#13-sample-datasets)
14. [Project Structure](#14-project-structure)
15. [Installation](#15-installation)
16. [API Reference](#16-api-reference)
17. [Built-in Examples](#17-built-in-examples)
18. [References](#18-references)

---

## 1. What This Project Does

Most machine learning finds *correlations*. This framework finds *causes*.

Given raw data (tabular CSV, images, text, or time series), the system:

1. **Discovers** the true causal DAG hidden in the data
2. **Identifies** whether causal effects can be estimated from observations
3. **Fits** structural equations from data — every coefficient is learned, nothing is hardcoded
4. **Estimates** Average Treatment Effects (ATE) and Conditional ATE (CATE)
5. **Answers counterfactuals** — "What would Y have been if X had been different?"
6. **Tests "but for" causation** — "Was X a necessary cause of Y for this individual?"
7. **Visualizes** the entire causal model interactively with live do(X=v) interventions

---

## 2. Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Set HuggingFace token (for image-to-DAG extraction)
set HF_TOKEN=hf_xxxxxxxxxxxx       # Windows CMD
$env:HF_TOKEN="hf_xxxxxxxxxxxx"    # PowerShell

# Launch the visualization app
python visualize.py
# Open browser: http://127.0.0.1:8050
```

Run a built-in example from Python:

```python
from examples.education_career import build_education_scm, build_education_dag
from causality.core.do_calculus import DoCalculus
from causality.core.counterfactual import ButForTest

scm = build_education_scm()
dag = build_education_dag()

# Interventional query: E[Wellbeing | do(Education=2)]
mean_wb = scm.interventional_mean("Wellbeing", {"Education": 2.0}, n=5000)
print(f"E[Wellbeing | do(Education=2)] = {mean_wb:.4f}")

# ATE of Education on Wellbeing
ate = scm.ate(treatment="Education", outcome="Wellbeing",
              t1=2.0, t0=0.0, n=5000)
print(f"ATE(Education -> Wellbeing) = {ate:.4f}")

# "But For" test
bf = ButForTest(scm, cause="Education", outcome="Wellbeing")
result = bf.test(
    observations={"SES": 1.0, "Health": 0.5, "Education": 2.0,
                  "Skill": 1.2, "Income": 1.5, "JobSat": 0.8, "Wellbeing": 1.1},
    factual_cause=2.0,
    counterfactual_cause=0.0,
)
print(result)
```

---

## 3. Pearl's Causal Hierarchy

Pearl's "Ladder of Causation" defines three levels of causal reasoning, each strictly more powerful than the one below:

```
Level 3 — COUNTERFACTUALS  (Imagination)
  "What would Y have been if X had been x' instead of x?"
  Notation:  Y_{X=x'}(u)
  Requires:  Full SCM  (structural equations + noise)
  Example:   "Would this patient have survived if given the other drug?"
  -----------------------------------------------------------------------
Level 2 — INTERVENTION  (Action / do-calculus)
  "What happens to Y if we force X = x?"
  Notation:  P(Y | do(X=x))
  Requires:  DAG + identification strategy (backdoor / frontdoor / IV)
  Example:   "What will cancer rates be if we ban smoking?"
  -----------------------------------------------------------------------
Level 1 — ASSOCIATION  (Seeing / Observation)
  "How are X and Y correlated in the data?"
  Notation:  P(Y | X=x)
  Requires:  Data only
  Example:   "Smokers have higher cancer rates than non-smokers."
```

**Key insight:** Level 1 (association) *cannot* answer Level 2 (intervention) questions. A drug that correlates with recovery may only be given to healthier patients — confounding prevents causal conclusions from correlation alone.

---

## 4. Structural Causal Models

An SCM is a 4-tuple **M = ⟨U, V, F, P(U)⟩**:

| Symbol | Meaning |
|--------|---------|
| **U** | Exogenous (background) variables — noise, hidden factors |
| **V** | Endogenous (observed) variables |
| **F** | Structural equations: each V_i = f_i(Pa(V_i), U_i) |
| **P(U)** | Joint distribution over exogenous noise |

### Structural Equations

Each observed variable is determined by its direct causes plus independent noise:

```
V_i = f_i( Pa(V_i), U_i )

where:
  Pa(V_i) = direct parents of V_i in the causal DAG
  U_i     = exogenous noise, independent across variables
  f_i     = structural (mechanism) function
```

### Education/Career Example (7 variables)

```
SES        = U_SES                                          U_SES ~ N(0, 1)
Health     = U_Health                                       U_Health ~ N(0, 1)
Education  = 0.6 * SES  + U_Edu                            U_Edu ~ N(0, 0.8)
Skill      = 0.5 * Education  + 0.3 * Health  + U_Skill    U_Skill ~ N(0, 0.5)
Income     = 0.7 * Skill  + 0.3 * Education  + 0.4 * SES
             + U_Inc                                        U_Inc ~ N(0, 0.5)
JobSat     = 0.6 * Skill  - 0.15 * Income  + U_JS          U_JS ~ N(0, 0.4)
Wellbeing  = 0.5 * Income  + 0.4 * JobSat  + 0.3 * Health
             + U_WB                                         U_WB ~ N(0, 0.3)
```

### Causal DAG for the Education/Career Example

```
    SES ─────────────────────────────────────┐
     │                                        v
     │──────────> Education ──────────> Income ──────┐
     │                 │                  │           v
     │                 └──────────> Skill ─────> JobSat ──> Wellbeing
     │                                                          ^
  Health ──────────────────────────────────────────────────────┘
     │
     └──────────────────> Skill
```

### Python API

```python
from causality.core.scm import SCM, StructuralEquation, GaussianNoise

eq_x = StructuralEquation("X", [], lambda pa, u: u, GaussianNoise(0, 1))
eq_y = StructuralEquation("Y", ["X"],
                           lambda pa, u: 0.7 * pa["X"] + u,
                           GaussianNoise(0, 0.5))
scm = SCM([eq_x, eq_y])

data   = scm.sample(n=1000)                    # observational
do_scm = scm.do({"X": 2.0})                   # do(X=2)
inter  = do_scm.sample(n=1000)                 # interventional
```

---

## 5. Do-Calculus

**do-calculus** is Pearl's complete axiomatic system for reasoning about interventions. It provides three syntactic rules for converting interventional expressions P(y | do(x)) into purely observational ones P(y | x) when possible.

### Graph Notation

| Symbol | Meaning |
|--------|---------|
| G | Original causal DAG |
| G_{X-bar} | G with all **incoming** edges to X removed (simulates do(X)) |
| G_{X-bar, Z-bar} | G_{X-bar} with all **outgoing** edges from Z removed |
| G_{X-bar, Z(W)} | G_{X-bar} with outgoing edges from Z removed only for Z not in ancestors of W |

### The Three Rules

**Rule 1 — Insertion/Deletion of Observations**

```
P(y | do(x), z, w) = P(y | do(x), w)

Applicable if:  (Y _|_ Z | X, W)  in  G_{X-bar}

Meaning: Z is irrelevant to Y given X and W
         (Z provides no additional information about Y once we control for X, W)
```

**Rule 2 — Action/Observation Exchange**

```
P(y | do(x), do(z), w) = P(y | do(x), z, w)

Applicable if:  (Y _|_ Z | X, W)  in  G_{X-bar, Z-bar}

Meaning: Intervening on Z is the same as observing Z
         (Z has no back-door path to Y after removing incoming edges of X and outgoing of Z)
```

**Rule 3 — Insertion/Deletion of Actions**

```
P(y | do(x), do(z), w) = P(y | do(x), w)

Applicable if:  (Y _|_ Z | X, W)  in  G_{X-bar, Z(W)}

Meaning: Intervening on Z has no effect on Y
         (Z does not affect Y at all, not even through W's ancestors)
```

### Python API

```python
from causality.core.dag import DAG
from causality.core.do_calculus import DoCalculus, CausalQuery

dag = DAG(
    nodes=["T", "M", "Y", "Z"],
    edges=[("Z", "T"), ("T", "M"), ("M", "Y"), ("Z", "Y")]
)
dc = DoCalculus(dag)

# Check which rules apply
r1 = dc.rule1_applicable(y={"Y"}, z={"M"}, x={"T"}, w=set())
r2 = dc.rule2_applicable(y={"Y"}, z={"M"}, x={"T"}, w=set())

# Full identification
query  = CausalQuery(outcome={"Y"}, treatments={"T": 1})
result = dc.identify(query, adjustment_vars={"Z"})
print(result.method)    # "backdoor", "frontdoor", or "failed"
print(result.formula)   # human-readable adjustment formula
```

---

## 6. Identification Strategies

### 6.1 Backdoor Criterion

A set Z satisfies the **backdoor criterion** for (T → Y) if:

```
1.  No node in Z is a descendant of T
2.  Z blocks every "backdoor path" from T to Y
    (paths that have an arrow INTO T, i.e., through confounders)
```

When Z satisfies backdoor:

```
P(Y | do(T=t)) = SUM_z  P(Y | T=t, Z=z) * P(Z=z)
```

**Smoking Example** — Genetics confounds Smoking → Cancer:

```
   Genetics
   /      \
  v        v
Smoking -> Tar -> Cancer

Backdoor path: Smoking <- Genetics -> Cancer
Adjustment set: {Genetics}
P(Cancer | do(Smoking)) = SUM_g  P(Cancer | Smoking, Genetics=g) * P(Genetics=g)
```

### 6.2 Front-door Criterion

A set M satisfies the **front-door criterion** for (T → Y) if:

```
1.  M intercepts ALL directed paths from T to Y
2.  There are no unblocked backdoor paths from T to M
3.  All backdoor paths from M to Y are blocked by T
```

Front-door adjustment formula:

```
P(Y | do(T=t)) = SUM_m  P(M=m | T=t)
                 * SUM_{t'} P(Y | T=t', M=m) * P(T=t')
```

### 6.3 Instrumental Variables

A variable Z is a valid **instrument** for estimating T → Y if:

```
1.  Relevance:   Z affects T  (Z not independent of T)
2.  Exclusion:   Z affects Y ONLY through T  (no direct Z -> Y path)
3.  Exogeneity:  Z is independent of all confounders of T -> Y
```

**Wald Estimator** (binary instrument):

```
ATE = ( E[Y | Z=1] - E[Y | Z=0] ) / ( E[T | Z=1] - E[T | Z=0] )
```

**2SLS (Two-Stage Least Squares)**:

```
Stage 1:  T-hat = alpha_0 + alpha_1 * Z         (regress T on Z)
Stage 2:  Y     = beta_0  + beta_1  * T-hat      (regress Y on fitted T)
beta_1 = causal effect of T on Y
```

---

## 7. Counterfactual Reasoning

### The AAP Procedure (Abduction–Action–Prediction)

Counterfactuals require individual-level reasoning. Given that individual *u* had X=x and Y=y, what would Y have been if X had been x'?

**Step 1 — ABDUCTION**

Infer the exogenous noise U that generated the observed facts:

```
P(U | E = e)

For additive noise  V_i = f_i(Pa(V_i)) + U_i:
  U_i = observed(V_i) - f_i(observed parents of V_i)
```

**Step 2 — ACTION**

Mutilate the SCM by applying the counterfactual intervention:

```
Replace the structural equation for X with  X = x'
(remove all incoming edges to X in the DAG)
```

**Step 3 — PREDICTION**

Propagate forward through the modified SCM using the abducted noise:

```
Y_{X=x'}(u) = value of Y in modified SCM with U = abducted values
```

### "But For" Test

Legal standard of necessary causation: *"But for X, Y would not have occurred."*

```python
from causality.core.counterfactual import ButForTest

bf     = ButForTest(scm, cause="Smoking", outcome="Cancer")
result = bf.test(
    observations={"Genetics": 1, "Smoking": 1, "Tar": 0.85, "Cancer": 1},
    factual_cause=1,          # what actually happened
    counterfactual_cause=0,   # what we're testing against
)
print(result.caused)               # True / False
print(result.factual_outcome)      # 1
print(result.counterfactual_outcome)  # 0  (would NOT have had cancer)
```

### Probability of Necessity, Sufficiency, and Both

```
PN  = P( Y_{X=0} = 0  |  X=1, Y=1 )
    = Probability Y would NOT have occurred had X not occurred
      (given X=1 and Y=1 were observed)

PS  = P( Y_{X=1} = 1  |  X=0, Y=0 )
    = Probability Y WOULD have occurred had X occurred
      (given X=0 and Y=0 were observed)

PNS = P( Y_{X=1} = 1,  Y_{X=0} = 0 )
    = Probability X was both necessary AND sufficient for Y
```

Bounds (when monotonicity holds):

```
PNS >= max(0, P(Y=1) - P(Y=1 | X=0))
PNS <= min(P(Y=1 | X=1), P(Y=0 | X=0))
```

```python
prob = bf.population_pn(n_samples=10000)
print(f"PN  = {prob.pn:.4f}")
print(f"PS  = {prob.ps:.4f}")
print(f"PNS = {prob.pns:.4f}")
```

---

## 8. SCM Learning from Data

Rather than hardcoding equations, the `SCMLearner` fits every structural equation directly from observed data after causal discovery.

### How It Works

For each node V_i with parents Pa(V_i) in the discovered DAG:

| Node type | Method | Equation fitted |
|-----------|--------|----------------|
| **Root** (no parents, continuous) | Estimate N(mu, sigma²) | `V ~ N(mean, std)` |
| **Root** (no parents, binary) | Estimate Bernoulli(p) | `V ~ Bernoulli(p)` |
| **Continuous child** | OLS regression | `V = b0 + sum(b_j * Pa_j) + e` |
| **Binary child** (0/1 values) | Logistic regression | `V = 1 if sigmoid(Xb) > U, U~Uniform` |

Residuals from OLS define `e ~ N(0, sigma_residual)`.

### Python API

```python
from causality.discovery.lingam import LiNGAM
from causality.learning.scm_learner import SCMLearner

# 1. Discover the DAG
dag = LiNGAM().fit(df)

# 2. Fit structural equations from data
learner = SCMLearner()
scm     = learner.fit(dag, df)

print(learner.summary())
# Income  =  + 0.700*Skill  + 0.300*Education  + 0.400*SES  + 0.021  +  e
#   R2 = 0.8472   n = 1000   noise_std = 0.4983

# 3. Use it normally — do(), counterfactuals, ATE all work
scm_do = scm.do({"Education": 2.0})
```

The SCMLearner stores per-node metadata accessible in the node inspector:
- Equation string with exact coefficients
- R² score (continuous) or accuracy (binary)
- Noise standard deviation
- Sample count used for fitting

---

## 9. Causal Discovery Algorithms

Given raw data, these algorithms recover the causal DAG.

### 9.1 PC Algorithm

**Type:** Constraint-based (conditional independence tests)
**Assumption:** Causal Faithfulness + Causal Sufficiency (no hidden common causes)

**Algorithm:**

```
Step 1 — Build complete undirected graph over all variables.

Step 2 — Remove edges by conditional independence:
  For each pair (X, Y) and conditioning set S:
    If X _|_ Y | S  then remove edge X -- Y

  Uses partial correlation test (continuous):
    t = r * sqrt(n - |S| - 2) / sqrt(1 - r²)   where r = partial correlation
    Remove edge if |t| < t_{alpha/2, n-|S|-2}

Step 3 — Orient v-structures (colliders):
  If X -- Z -- Y, X not adjacent to Y, and Z not in the separation set of X,Y:
    Orient as  X -> Z <- Y   (Z is a collider)

Step 4 — Apply Meek's orientation rules to orient remaining edges
  without creating new v-structures or directed cycles.
```

```python
from causality.discovery.pc import PCAlgorithm

dag = PCAlgorithm(alpha=0.05).fit(df)
```

### 9.2 NOTEARS

**Type:** Continuous optimization (score-based)
**Key idea:** Express the DAG acyclicity constraint as a differentiable function

**Acyclicity constraint** (Zheng et al., 2018):

```
h(W) = tr( e^(W o W) ) - d = 0

where W = weighted adjacency matrix
      W o W = element-wise square
      e^A = matrix exponential
      d = number of variables

h(W) = 0  iff  W encodes a DAG
```

**Optimization problem:**

```
min  (1/2n) || X - X*W ||_F²  +  lambda * ||W||_1

subject to  h(W) = 0
```

Solved with Augmented Lagrangian Method (ALM):

```
L(W, alpha, rho) = f(W) + alpha * h(W) + (rho/2) * h(W)²
```

```python
from causality.discovery.notears import NOTEARS

dag = NOTEARS(lambda1=0.1).fit(df)
```

### 9.3 DirectLiNGAM

**Type:** ICA-based (exploits non-Gaussianity)
**Assumption:** Non-Gaussian noise + linear structural equations
**Advantage:** Identifies a unique causal order (not just a Markov equivalence class)

**Model:**

```
X = B * X  +  e,  where  e_i are non-Gaussian, independent

Causal order found by: pick variable X_k with residuals most independent
of all others (using HSIC or kurtosis-based measure), assign it earliest
in causal order, regress it out, repeat.
```

**Kurtosis-based independence measure:**

```
kurt(e) = E[e^4] / (E[e^2])^2 - 3

Independent non-Gaussian signals: kurt(e_i) != 0
Gaussian: kurt = 0  (cannot be identified)
```

```python
from causality.discovery.lingam import LiNGAM

dag = LiNGAM().fit(df)
```

**Algorithm comparison:**

| | PC | NOTEARS | LiNGAM |
|--|--|--|--|
| **Data type** | Any | Continuous | Continuous |
| **Noise assumption** | Any | Gaussian | Non-Gaussian |
| **Output** | CPDAG (equiv. class) | DAG | DAG (unique) |
| **Handles hidden confounders** | No | No | No |
| **Best for** | General use | Large graphs | Linear + non-Gaussian |

---

## 10. Causal Effect Estimation

### Average Treatment Effect (ATE)

```
ATE = E[Y(1) - Y(0)] = E[Y | do(T=1)] - E[Y | do(T=0)]
```

**Methods implemented:**

**Regression Adjustment (G-formula):**

```
ATE = (1/n) * SUM_i [ mu(1, X_i) - mu(0, X_i) ]

where mu(t, x) = E[Y | T=t, X=x]  (fitted outcome model)
```

**Inverse Probability Weighting (IPW):**

```
ATE = (1/n) * SUM_i [ T_i*Y_i / e(X_i)  -  (1-T_i)*Y_i / (1-e(X_i)) ]

where e(X_i) = P(T=1 | X_i)  (propensity score)
```

**Doubly Robust (AIPW) — recommended:**

```
ATE = (1/n) * SUM_i [
    mu(1, X_i) - mu(0, X_i)
  + T_i     * (Y_i - mu(1, X_i)) / e(X_i)
  - (1-T_i) * (Y_i - mu(0, X_i)) / (1-e(X_i))
]
```

Doubly robust means: consistent if *either* the outcome model OR the propensity model is correctly specified (but not necessarily both).

```python
from causality.inference.estimators import ATEEstimator

est = ATEEstimator(method="doubly_robust", dag=dag)
ate, se = est.estimate(df, treatment="Education", outcome="Wellbeing",
                       adjustment_set={"SES", "Health"})
print(f"ATE = {ate:.4f}  (SE = {se:.4f})")
```

### Conditional Average Treatment Effect (CATE)

```
CATE(x) = E[Y(1) - Y(0) | X = x]
```

**Meta-learners:**

| Learner | Description |
|---------|-------------|
| **T-learner** | Two separate outcome models: mu_0(x), mu_1(x). CATE = mu_1(x) - mu_0(x) |
| **S-learner** | One model with T as a feature: mu(t, x). CATE = mu(1, x) - mu(0, x) |
| **X-learner** | T-learner + propensity-weighted imputed CATEs. Best for imbalanced T |

```python
from causality.inference.estimators import CATEEstimator

cate = CATEEstimator(method="t_learner")
cate.fit(df, treatment="Education", outcome="Wellbeing",
         covariates=["SES", "Health", "Skill"])
tau = cate.predict(df[["SES", "Health", "Skill"]])  # individual-level effects
```

---

## 11. Multimodal Causal Analysis

The framework supports four data modalities, all implementing `BaseEncoder`:

| Modality | Class | Primary method | Fallback |
|----------|-------|----------------|---------|
| **Tabular** | `TabularEncoder` | StandardScaler + OHE + PCA | — |
| **Text** | `TextEncoder` | SBERT sentence embeddings | TF-IDF + SVD |
| **Image** | `ImageEncoder` | ResNet18/50 features | Histogram |
| **Time Series** | `TimeSeriesEncoder` | ROCKET transform | Statistical features |

Fusion strategies: `concat`, `mean`, `attention`

```python
from causality.multimodal.fusion import MultimodalFusion

fusion = MultimodalFusion(strategy="attention")
X = fusion.fit_transform(
    tabular=df_tab,
    text=["patient notes..."],
    images=[img_array],
)
```

**Granger Causality** (time series):

```
Test: Does past of X improve prediction of Y beyond past of Y alone?
F-statistic on the additional lag terms of X in:
  Y_t = alpha + SUM beta_i * Y_{t-i} + SUM gamma_i * X_{t-i} + e_t
```

---

## 12. Interactive Visualization App

Launch with:

```bash
python visualize.py
# App available at: http://127.0.0.1:8050
```

### 12.1 Tab 1 — Discover & Analyze

```
+------------------------------------------------------+
|  UPLOAD CSV                                          |
|  [ Drag & Drop or Browse .csv file ]                 |
|  Preview: filename.csv, 1000 rows x 7 cols           |
+------------------------------------------------------+
|  UPLOAD IMAGE (Feature Analysis / Graph Extraction)  |
|  [ Drag & Drop or Browse PNG/JPG ]                   |
|  Vision model: [ Qwen3-VL 8B (recommended) v ]       |
|  Mode:  (o) HF API  ( ) Local                        |
|  [ Extract Causal Graph from Image ]                 |
+------------------------------------------------------+
|  BUILD GRAPH MANUALLY                                |
|  Nodes: SES, Education, Income, Wellbeing            |
|  Edges: SES->Education, Education->Income, ...       |
|  [ Build Graph ]                                     |
+------------------------------------------------------+
|  BUILT-IN EXAMPLES                                   |
|  [ Smoking/Cancer ]  [ Education/Career ]  [ Confounded ] |
+------------------------------------------------------+
|  DISCOVERY ALGORITHM                                 |
|  [ PC v ]  Alpha: 0.05                               |
|  Treatment: [ Education v ]  Outcome: [ Wellbeing v ]|
|  [ Run Causal Discovery ]                            |
+------------------------------------------------------+
|  IDENTIFICATION RESULT                               |
|  Method: Backdoor adjustment                         |
|  Adjustment set: {SES, Health}                       |
|  Formula: P(Y|do(T)) = SUM_z P(Y|T,Z=z)*P(Z=z)      |
+------------------------------------------------------+
|  [ Open in Visualizer (Tab 2) ]                      |
+------------------------------------------------------+
```

**Workflow:**

1. **Upload a CSV** → preview shows row/column count
2. **Select algorithm** (PC / NOTEARS / LiNGAM) and alpha threshold
3. **Set Treatment and Outcome** variables from dropdowns
4. **Click Run Causal Discovery** → DAG discovered + SCM fitted from data
5. **See identification result** — which adjustment formula applies
6. **Open in Visualizer** to explore interventions

**Image Upload modes:**

- **Graph image** → uses HuggingFace Vision API (Qwen3-VL-8B) to extract nodes and edges → DAG loaded directly
- **Data image** → extracts per-row R/G/B/Brightness/Contrast/Saturation features → runs discovery on those features

### 12.2 Tab 2 — Visualize & Intervene

```
+-----------------------------------------+---------------------------+
|                                         |  NODE INSPECTOR           |
|   [Causal graph — Cytoscape]            |  Income         MEDIATOR  |
|                                         |  Type:    Mediator        |
|  (SES) -----> [Education] ----> <Income>|  Parents: Skill, Edu, SES |
|     \                              |    |  Children: JobSat,Wellbeing|
|      \----> (Health) ----> <Skill> |    |                           |
|                               \    v    |  Structural Equation      |
|                                -> {WB}  |  (fitted from data)       |
|                                         |  Income = +0.700*Skill    |
|  Legend:                                |         + 0.300*Education |
|  (o) Exogenous root                     |         + 0.400*SES       |
|  [.] Mediator                           |         + 0.000 + e       |
|  [T] Treatment (orange)                 |    Skill    +0.7000       |
|  {O} Outcome (red diamond)              |    Edu      +0.3000       |
|  {Y} Intervened do(X=v) (gold)          |    SES      +0.4000       |
|                                         |    n = 1000  R2 = 0.847   |
+-----------------------------------------+---------------------------+
|  DO(X=V) INTERVENTIONS                  |  D-SEPARATION: X _|_ Y|Z |
|  Variable [ Income  v ] Value [  30  ]  |  X [ SES  v ] Y [WB v]   |
|  [ + Add ]                              |  Z [ Education, Income v ]|
|                                         |  [ Check ]                |
|  do(Health = 30)               [x]      |  RESULT: INDEPENDENT      |
|  do(Income = 30)               [x]      |  SES _|_ WB | {Edu,Inc}   |
|  [ Apply All ]  [ Clear ]               +---------------------------+
+-----------------------------------------+  BUT FOR TEST             |
|  [Sample SCM] [n=500 v]                 |  Cause: [Education v]     |
|  [Bar chart of sampled distributions]   |  Outcome: [Wellbeing v]   |
|                                         |  Observations: [inputs]   |
|                                         |  Factual value: [ 2.0 ]   |
|                                         |  Counterfactual: [ 0.0 ]  |
|                                         |  [ Run But For Test ]     |
|                                         |  Result: DID CAUSE        |
+-----------------------------------------+---------------------------+
```

**Features:**

| Feature | How to use |
|---------|-----------|
| **Click a node** | Opens Node Inspector showing fitted equation, coefficients, R², noise |
| **do(X=v) intervention** | Select variable, enter value, click +, then Apply All — graph highlights intervened nodes in gold, dashed edges show cuts |
| **d-Separation query** | Pick X, Y, conditioning set Z → see if X _|_ Y given Z |
| **"But For" test** | Set observations, factual and counterfactual cause values → causal verdict |
| **Sample SCM** | Draw N samples from current SCM (with any active interventions) → bar charts |

### 12.3 Image-to-DAG Extraction

The app can read a hand-drawn or printed causal diagram image and extract its structure automatically using a vision language model.

**Requirements:**
- HuggingFace account (free): https://huggingface.co
- Token from: https://huggingface.co/settings/tokens

**Set your token (one time):**

```cmd
# Windows CMD (permanent):
setx HF_TOKEN "hf_xxxxxxxxxxxx"

# Windows PowerShell (permanent):
[System.Environment]::SetEnvironmentVariable("HF_TOKEN","hf_xxxxxxxxxxxx","User")
```

**Supported vision models (via HF Router API):**

| Model | Size | Notes |
|-------|------|-------|
| `Qwen/Qwen3-VL-8B-Instruct` | 8B | **Recommended** — fast, accurate |
| `Qwen/Qwen3-VL-30B-A3B-Instruct` | 30B | Higher accuracy |
| `Qwen/Qwen2.5-VL-72B-Instruct` | 72B | Best quality, slower |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | 17B | Good alternative |

**How it works:**

1. Image is resized to max 1024px (JPEG, 85% quality) to minimize payload
2. Sent to `https://router.huggingface.co/v1/chat/completions`
3. Model returns JSON: `{"nodes": [...], "edges": [[src, tgt], ...]}`
4. DAG is built and loaded into the visualizer

---

## 13. Sample Datasets

Pre-generated data files are in `sample_data/`. Each has 1 000 rows, comma-separated, ready to upload as CSV.

### smoking_cancer.txt

```
Genetics,Smoking,Tar,Cancer
0.0,0.0,0.0,0.0
1.0,1.0,0.8434,1.0
...
```

| Column | Type | Role |
|--------|------|------|
| Genetics | Binary (0/1) | Exogenous root — unobserved confounder |
| Smoking | Binary (0/1) | Treatment |
| Tar | Continuous | Mediator (front-door variable) |
| Cancer | Binary (0/1) | Outcome |

True causal structure:

```
Genetics ----> Smoking ----> Tar ----> Cancer
    \__________________________________^
                 (confounding path)
```

Discovery tip: Use LiNGAM. True ATE(Smoking→Cancer) ≈ 0.26 (naive OLS ≈ 0.42 — biased due to Genetics).

---

### education_career.txt

```
SES,Health,Education,Skill,Income,JobSat,Wellbeing
0.3047,-0.0593,-0.1787,0.5174,0.5570,0.1237,0.3777
...
```

| Column | Type | Role |
|--------|------|------|
| SES | Continuous | Socioeconomic Status — exogenous root |
| Health | Continuous | Baseline health — exogenous root |
| Education | Continuous | Treatment (years of education) |
| Skill | Continuous | Mediator |
| Income | Continuous | Mediator |
| JobSat | Continuous | Mediator (job satisfaction) |
| Wellbeing | Continuous | Outcome |

True causal structure:

```
SES ──────────────────────────────> Income
 |                                     ^
 └────> Education ──> Skill ──────────┤
                 \                     |
                  └──> Income          └──> Wellbeing
                                              ^
Health ──────> Skill                          |
     \                                        |
      └──────────────────────────────────────┘
```

Discovery tip: Use LiNGAM. True ATE(Education→Wellbeing) ≈ 0.445 via three paths.

---

### confounded.txt

```
Confounder,Treatment,Outcome
0.3047,1.0,2.0178
-1.0400,0.0,-1.1649
...
```

| Column | Type | Role |
|--------|------|------|
| Confounder | Continuous | Hidden common cause |
| Treatment | Binary (0/1) | Treatment |
| Outcome | Continuous | Outcome |

True ATE(Treatment→Outcome) = **2.0** exactly.
Naive OLS estimate is biased upward due to confounding.
Backdoor adjustment on {Confounder} recovers the true ATE.

---

## 14. Project Structure

```
Causality Project/
│
├── causality/                      # Core library
│   ├── core/
│   │   ├── dag.py                  # DAG class: d-separation, do(), graph mutilation
│   │   ├── scm.py                  # SCM class: structural equations, sampling, do()
│   │   ├── do_calculus.py          # Pearl's 3 rules, backdoor, frontdoor, identification
│   │   └── counterfactual.py       # AAP procedure, ButForTest, PN/PS/PNS
│   │
│   ├── discovery/
│   │   ├── pc.py                   # PC algorithm (constraint-based)
│   │   ├── notears.py              # NOTEARS (continuous optimization)
│   │   └── lingam.py               # DirectLiNGAM (ICA-based)
│   │
│   ├── inference/
│   │   ├── identification.py       # CausalIdentification wrapper
│   │   ├── estimators.py           # ATEEstimator (DR/IPW/regression), CATEEstimator
│   │   └── iv.py                   # Instrumental Variables (Wald, 2SLS, GMM)
│   │
│   ├── learning/
│   │   └── scm_learner.py          # SCMLearner: fit equations from data
│   │
│   ├── multimodal/
│   │   ├── base.py                 # BaseEncoder ABC
│   │   ├── tabular.py              # TabularEncoder (StandardScaler + PCA)
│   │   ├── text.py                 # TextEncoder (SBERT / TF-IDF)
│   │   ├── image.py                # ImageEncoder (ResNet / histogram)
│   │   ├── timeseries.py           # TimeSeriesEncoder (ROCKET / statistical)
│   │   └── fusion.py               # MultimodalFusion (concat/mean/attention)
│   │
│   └── visualization/
│       └── app.py                  # Full two-tab Dash app
│
├── examples/
│   ├── smoking_cancer.py           # 4-node SCM: Genetics->Smoking->Tar->Cancer
│   ├── education_career.py         # 7-node SCM: SES/Health->Education->Skill->...
│   ├── but_for_test.py             # Legal/medical/policy "but for" scenarios
│   └── multimodal_causal.py        # Tabular + text + time series fusion
│
├── sample_data/
│   ├── smoking_cancer.txt          # 1000-row CSV for smoking example
│   ├── education_career.txt        # 1000-row CSV for education example
│   └── confounded.txt              # 1000-row CSV for confounded example
│
├── tests/
│   ├── test_dag.py
│   ├── test_do_calculus.py
│   ├── test_counterfactual.py
│   └── test_pipeline.py
│
├── visualize.py                    # App launcher
├── requirements.txt
└── README.md
```

---

## 15. Installation

### Requirements

- Python 3.9+
- Windows / macOS / Linux

### Install

```bash
# Clone or extract the project
cd "Causality Project"

# Install all dependencies
pip install -r requirements.txt
```

### Core dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `scipy`, `pandas` | Numerical computation |
| `networkx` | DAG representation, d-separation |
| `scikit-learn` | Regression, classification, cross-fitting |
| `torch` | Neural encoders (image, time series) |
| `statsmodels` | Statistical tests, IV estimation |
| `dash`, `dash-cytoscape` | Interactive web visualization |
| `huggingface_hub` | Vision API for image-to-DAG extraction |
| `Pillow` | Image resizing before API submission |

### Optional dependencies

```bash
pip install sentence-transformers  # SBERT text encoding (better than TF-IDF)
pip install torchvision             # ResNet image encoding
pip install sktime                  # ROCKET time series
```

### HuggingFace Token (for image extraction)

```bash
# 1. Sign up free at https://huggingface.co
# 2. Go to https://huggingface.co/settings/tokens
# 3. Create a token with "Read" permissions
# 4. Set it permanently:

# Windows CMD
setx HF_TOKEN "hf_xxxxxxxxxxxx"

# Windows PowerShell
[System.Environment]::SetEnvironmentVariable("HF_TOKEN","hf_xxxxxxxxxxxx","User")

# macOS/Linux
echo 'export HF_TOKEN="hf_xxxxxxxxxxxx"' >> ~/.bashrc
source ~/.bashrc
```

---

## 16. API Reference

### DAG

```python
from causality.core.dag import DAG

dag = DAG(nodes=["X","Y","Z"], edges=[("X","Y"),("X","Z")])

dag.nodes                              # list of node names
dag.edges                              # list of (source, target) tuples
dag.parents("Y")                       # {"X"}
dag.children("X")                      # {"Y", "Z"}
dag.ancestors("Y")                     # {"X"}
dag.descendants("X")                   # {"Y", "Z"}
dag.topological_order()                # ["X", "Y", "Z"]
dag.d_separated({"X"}, {"Z"}, {"Y"})   # True/False

dag.do({"X"})                          # new DAG with incoming edges to X removed
dag.do_z_bar({"Z"})                    # Rule 2 graph mutilation
dag.do_z_w_bar({"Z"}, {"W"})           # Rule 3 graph mutilation
```

### SCM

```python
from causality.core.scm import SCM, StructuralEquation, GaussianNoise

scm.sample(n=1000)                           # dict of numpy arrays
scm.sample(n=1000, rng=np.random.default_rng(42))

scm.do({"X": 2.0})                           # hard intervention, returns new SCM
scm.soft_do({"X": lambda pa, u: pa["Z"]+u})  # soft intervention

scm.interventional_mean("Y", {"X": 1.0}, n=5000)   # E[Y | do(X=1)]
scm.ate("X", "Y", t1=1.0, t0=0.0, n=5000)          # ATE

scm.abduct_noise(observations={"X": 1.5, "Y": 2.3})  # infer noise values
scm.dag                                               # underlying DAG
scm.summary()                                         # print equation summary
```

### DoCalculus

```python
from causality.core.do_calculus import DoCalculus, CausalQuery

dc = DoCalculus(dag)

dc.rule1_applicable(y, z, x, w)          # bool
dc.rule2_applicable(y, z, x, w)          # bool
dc.rule3_applicable(y, z, x, w)          # bool

dc.satisfies_backdoor(treatment, outcome, z)    # bool
dc.find_backdoor_set(treatment, outcome)         # set or None
dc.backdoor_adjustment(data, treatment, outcome, z)  # float (ATE)

dc.satisfies_frontdoor(treatment, outcome, m)    # bool
dc.frontdoor_adjustment(data, treatment, outcome, m)  # float (ATE)

query  = CausalQuery(outcome={"Y"}, treatments={"T": 1})
result = dc.identify(query, adjustment_vars={"Z"})
```

### SCMLearner

```python
from causality.learning.scm_learner import SCMLearner

learner = SCMLearner(standardize=True, min_samples=30)
scm = learner.fit(dag, df)

learner.summary()         # prints all fitted equations with R²
learner.get_meta("Y")     # dict with type, equation_str, coefficients, r2, ...
learner.all_meta()        # dict of all nodes' metadata
```

### ButForTest

```python
from causality.core.counterfactual import ButForTest

bf = ButForTest(scm, cause="X", outcome="Y")

result = bf.test(
    observations={"X": 1, "Y": 1, ...},
    factual_cause=1,
    counterfactual_cause=0,
)
result.caused                    # bool
result.factual_outcome           # float
result.counterfactual_outcome    # float
result.difference                # float

probs = bf.population_pn(n_samples=10000)
probs.pn    # Probability of Necessity
probs.ps    # Probability of Sufficiency
probs.pns   # Probability of Necessity and Sufficiency
```

### ATEEstimator

```python
from causality.inference.estimators import ATEEstimator

est = ATEEstimator(method="doubly_robust", dag=dag)  # or "ipw", "regression"
ate, se = est.estimate(df, treatment="T", outcome="Y",
                        adjustment_set={"Z1", "Z2"})
```

### CATEEstimator

```python
from causality.inference.estimators import CATEEstimator

cate = CATEEstimator(method="t_learner")  # or "s_learner", "x_learner"
cate.fit(df, treatment="T", outcome="Y", covariates=["X1", "X2"])
tau = cate.predict(df[["X1", "X2"]])  # array of individual effects
```

---

## 17. Built-in Examples

### Run the Smoking/Cancer Example

```bash
python examples/smoking_cancer.py
```

Output shows:
- Naive ATE ≈ 0.42 (biased by Genetics confounder)
- True ATE ≈ 0.26 (via front-door / do-calculus)
- "But For" test for individual with Genetics=0
- PN / PS / PNS values

### Run the Education/Career Example

```bash
python examples/education_career.py
```

Output shows:
- Backdoor identification with adjustment set {SES, Health}
- Doubly Robust ATE estimate ≈ 0.445
- CATE by SES level (low vs high)
- Counterfactual: what if SES had been 2.0 instead of 0.0?
- Interventional policy sweep: ATE vs Education level 0–3

### Run the "But For" Test Scenarios

```bash
python examples/but_for_test.py
```

Three scenarios:
1. **Legal**: Traffic accident — "But for running the red light, would the accident have occurred?"
2. **Medical**: Medication — "Was the drug a necessary cause of recovery?"
3. **Policy**: Job training — "Did the programme cause employment?"

### Run the Multimodal Example

```bash
python examples/multimodal_causal.py
```

Combines tabular features + clinical text notes + time-series vitals.
Compares DR-ATE from multimodal fusion vs tabular-only.

---

## 18. References

1. **Pearl, J.** (2000). *Causality: Models, Reasoning, and Inference*. Cambridge University Press.
   - SCM framework, do-calculus, AAP counterfactual procedure, PN/PS/PNS

2. **Pearl, J.** (1995). Causal diagrams for empirical research. *Biometrika*, 82(4), 669–688.
   - Original do-calculus rules

3. **Spirtes, P., Glymour, C., & Scheines, R.** (2000). *Causation, Prediction, and Search* (2nd ed.). MIT Press.
   - PC algorithm, constraint-based causal discovery

4. **Zheng, X., et al.** (2018). DAGs with NO TEARS: Continuous optimization for structure learning. *NeurIPS 2018*.
   - NOTEARS algorithm, acyclicity constraint h(W)

5. **Shimizu, S., et al.** (2011). DirectLiNGAM: A direct method for learning a linear non-Gaussian structural equation model. *JMLR*, 12, 1225–1248.
   - DirectLiNGAM algorithm

6. **Robins, J.M., Rotnitzky, A., & Zhao, L.P.** (1994). Estimation of regression coefficients when some regressors are not always observed. *JASA*, 89(427), 846–866.
   - Doubly Robust / AIPW estimator

7. **Künzel, S.R., et al.** (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *PNAS*, 116(10), 4156–4165.
   - T/S/X-learner meta-learners for CATE

8. **Halpern, J.Y.** (2016). *Actual Causality*. MIT Press.
   - Formal treatment of "but for" and actual causation

9. **Hernán, M.A. & Robins, J.M.** (2020). *Causal Inference: What If*. Chapman & Hall/CRC.
   - Potential outcomes framework, IPW, G-formula

---

---

**Causeway** — *A structured path from raw data to true causes.*

*Built with Python 3.12 · Dash 4.x · NetworkX 3.x · scikit-learn · PyTorch*
