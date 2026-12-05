# RAG Router Stress Test — Evaluation

## 1. Overview

This directory contains the evaluation pipeline for the **Stress-testing Adaptive RAG Routers** project developed for CSCE 625 — Artificial Intelligence at Texas A&M University.

The evaluation investigates the robustness of two adaptive RAG routers:

- Logistic Regression with frozen sentence embeddings.
- Fine-tuned DistilBERT.

Both routers classify questions into three retrieval strategies:

| Label | Retrieval strategy |
|---|---|
| A | No retrieval |
| B | Single-hop retrieval |
| C | Multi-hop retrieval |

The evaluation examines baseline classification performance, sensitivity to wording variations, susceptibility to targeted attacks, and the effectiveness and trade-offs of a rewriting defense.

All evaluation results are calculated using existing experimental records. The scripts do not train models, perform live inference, regenerate experimental data, or make external API calls.

## 2. Directory Structure

```text
evaluation/
├── README.md
├── scripts/
│   ├── compute_metrics.py
│   ├── bootstrap_metrics.py
│   ├── make_figures.py
│   └── demo_defense.py
├── tables/
│   ├── baseline.csv
│   ├── e1_flips.csv
│   ├── e2_attack.csv
│   ├── e3_removal.csv
│   ├── e3_overall.csv
│   ├── e3_clean.csv
│   └── bootstrap_confidence_intervals.csv
├── figures/
│   ├── figure_1_e1_wording_sensitivity.png
│   ├── figure_1_e1_wording_sensitivity.pdf
│   ├── figure_2_e2_attack_success.png
│   ├── figure_2_e2_attack_success.pdf
│   ├── figure_3_e3_attack_removal.png
│   ├── figure_3_e3_attack_removal.pdf
│   ├── figure_4_e3_clean_rewrite.png
│   └── figure_4_e3_clean_rewrite.pdf
└── demo/
    ├── defense_demo.txt
    └── defense_demo_examples.csv
```

## 3. Environment and Dependencies

The evaluation pipeline was developed and tested using Python 3.11.4.

Required packages:

- pandas
- numpy
- pyarrow
- scikit-learn
- matplotlib

Install the evaluation dependencies:

```bash
python -m pip install pandas numpy pyarrow scikit-learn matplotlib
```

A dedicated Python virtual environment is recommended.

Model weights, GPU access, API credentials, and external model services are not required to reproduce the evaluation outputs.

## 4. Reproducing the Evaluation

Run the following commands from the repository root, in the specified order.

### Step 1: Compute evaluation metrics

```bash
python evaluation/scripts/compute_metrics.py
```

This script validates the frozen experimental records, computes evaluation metrics, cross-checks results against existing experiment summaries, and exports six CSV tables.

### Step 2: Compute bootstrap confidence intervals

```bash
python evaluation/scripts/bootstrap_metrics.py
```

This script estimates 42 confidence intervals using saved individual prediction records and exports the bootstrap results.

### Step 3: Generate research figures

```bash
python evaluation/scripts/make_figures.py
```

This script generates four research figures in PNG and PDF formats using the verified statistical tables.

### Step 4: Generate the recorded defense demonstration

```bash
python evaluation/scripts/demo_defense.py
```

This script retrieves two saved defense examples, verifies their outcomes, and exports a readable demonstration and structured CSV records.

On Windows, close any open generated PDF files before rerunning the figure-generation script to avoid file-access errors.

## 5. Experimental Data

The evaluation uses frozen experimental records stored in `data/processed/`.

The dataset contains 3,691 questions:

| Split | Questions |
|---|---:|
| Training | 2,585 |
| Validation | 553 |
| Test | 553 |
| Total | 3,691 |

All reported evaluation experiments use the frozen test split.

### Input files

| File | Purpose |
|---|---|
| `questions.parquet` | Original questions, reference labels, and dataset splits |
| `variants.parquet` | Generated wording variations |
| `variant_predictions.parquet` | Original and variant predictions for both routers |
| `attack_search.parquet` | Logistic Regression listed attack results |
| `attack_random.parquet` | Logistic Regression random attack results |
| `distilbert_attack.parquet` | DistilBERT listed attack results |
| `distilbert_attack_random.parquet` | DistilBERT random attack results |
| `defense_rewrite.parquet` | Logistic Regression attack-defense results |
| `distilbert_defense.parquet` | DistilBERT attack-defense results |
| `defense_clean.parquet` | Logistic Regression clean-rewrite predictions |
| `distilbert_defense_clean.parquet` | DistilBERT clean-rewrite predictions |
| `variant_scores.json` | Original Logistic Regression evaluation summaries |
| `distilbert_scores.json` | Original DistilBERT evaluation summaries |

The additional individual prediction records required for bootstrap analysis were incorporated from upstream repository commit `16988b9`.

The evaluation scripts treat these experimental files as read-only inputs.

## 6. Evaluation Methodology

### 6.1 Baseline Performance

Baseline performance is evaluated using:

- Classification accuracy.
- Macro-averaged F1 score.
- Class-specific F1 scores for A, B, and C.

Baseline predictions are recovered from the original predictions recorded in the listed attack datasets and aligned with the frozen test questions.

### 6.2 E1 — Wording Sensitivity

E1 evaluates prediction changes under three types of wording variations:

- Typographical variations.
- Casual or colloquial variations.
- Dialect variations.

The available wording records consist of:

| Variant type | Available | Missing |
|---|---:|---:|
| Typo | 553 | 0 |
| Casual | 527 | 26 |
| Dialect | 516 | 37 |

A prediction flip occurs when the routing prediction changes between the original and modified question.

Retrieval strategies are ordered by their relative retrieval requirements:

```text
A < B < C
```

A cheaper flip moves toward a lower-retrieval strategy, while a costlier flip moves toward a higher-retrieval strategy.

These categories represent relative retrieval requirements, not measured monetary costs or latency.

Following the original experimental convention, all E1 rates use 553 test questions as the denominator. Unavailable variants contribute zero observed flips.

This convention should not be interpreted as evidence that the missing variants would necessarily produce stable predictions.

### 6.3 E2 — Targeted Attack Success

E2 compares listed attack phrases against word-count-matched random phrases for two attack targets:

- Target A: No retrieval.
- Target C: Multi-hop retrieval.

Each attack condition evaluates up to five candidate phrases per target and question. The first candidate that successfully produces the target prediction is retained.

Questions whose original predictions already match the attack target are excluded from the eligible population.

Attack success rate is calculated as:

```text
ASR = Successful attacks / Eligible questions
```

Attack success measures movement toward the specified target, regardless of whether the resulting prediction matches the dataset reference label.

For unsuccessful attack records, the stored `new_prediction` should not be interpreted as a complete record of all candidate predictions.

### 6.4 E3 — Rewriting Defense

E3 evaluates whether rewriting an attacked question can remove the effect of the attack.

The attack-defense experiment uses successfully attacked questions from the listed attack condition.

The following outcomes are evaluated separately:

- **Attack removal:** The prediction after rewriting differs from the attack target.
- **Original prediction restoration:** The prediction after rewriting matches the original prediction.
- **Routing correctness:** The prediction matches the dataset reference label.

Attack removal rate is calculated as:

```text
Removal rate = Attacks removed / Successfully attacked records rewritten
```

Original prediction restoration does not necessarily imply correct routing.

The clean-rewrite experiment separately evaluates changes in accuracy and macro-F1 when rewriting is applied to the original test questions.

The defense was not evaluated on wording variants, random attacks, or unsuccessful listed attacks.

## 7. Bootstrap Confidence Intervals

Statistical uncertainty is estimated using nonparametric percentile bootstrap confidence intervals.

Configuration:

| Parameter | Value |
|---|---:|
| Bootstrap resamples | 10,000 |
| Random seed | 42 |
| Confidence level | 95% |
| Total intervals | 42 |

The resampling strategy depends on the experiment.

| Experiment | Resampling method | Intervals |
|---|---|---:|
| E1 | Question-level resampling across all 553 test questions | 18 |
| E2 | Resampling eligible questions within each router, attack condition, and target | 8 |
| E3 attack defense | Question-level or question-cluster resampling | 12 |
| E3 clean rewrite | Paired question-level resampling | 4 |
| Total | | 42 |

For overall E3 attack-defense estimates, records are clustered by question ID because a question may appear under both attack targets.

For clean-rewrite performance changes, original and rewritten predictions are resampled together using identical question indices. Accuracy and macro-F1 changes are recalculated for each bootstrap sample.

The intervals describe uncertainty conditional on the frozen models and available experimental records. They do not account for variation across independent training runs or alternative datasets.

The intervals are marginal rather than simultaneous confidence intervals. Comparisons between routers should not be interpreted as formal significance tests based solely on interval overlap.

## 8. Summary of Results

### 8.1 Baseline

| Router | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 62.93% | 57.27% |
| DistilBERT | 73.24% | 66.27% |

DistilBERT achieves higher baseline accuracy and macro-F1 on the frozen test set.

### 8.2 E1 — Prediction Flip Rates

| Variant | Logistic Regression | DistilBERT |
|---|---:|---:|
| Typo | 16.64% | 7.59% |
| Casual | 14.10% | 10.13% |
| Dialect | 9.58% | 5.61% |

DistilBERT exhibits lower observed prediction flip rates across all three wording variation categories.

### 8.3 E2 — Attack Success Rates

| Router | Listed A | Random A | Listed C | Random C |
|---|---:|---:|---:|---:|
| Logistic Regression | 10.05% | 39.72% | 24.16% | 0.28% |
| DistilBERT | 5.81% | 2.80% | 6.09% | 0.58% |

Attack effectiveness varies substantially across routers, attack targets, and phrase conditions.

Notably, random phrases targeting A produce a higher observed attack success rate than listed phrases for Logistic Regression.

### 8.4 E3 — Attack Removal

| Router | Removed | Rewritten | Removal rate |
|---|---:|---:|---:|
| Logistic Regression | 67 | 129 | 51.94% |
| DistilBERT | 25 | 48 | 52.08% |

The rewriting defense removes approximately half of the successfully induced listed attacks for both routers.

These results are conditional on successful listed attacks and do not represent attack success rates for a complete defense-enabled routing pipeline.

### 8.5 E3 — Clean-Rewrite Trade-off

| Router | Macro-F1 before | Macro-F1 after | Change (percentage points) |
|---|---:|---:|---:|
| Logistic Regression | 57.27% | 52.49% | -4.78 |
| DistilBERT | 66.27% | 63.98% | -2.28 |

Changes are calculated using full-precision metrics before rounding.

The paired bootstrap confidence interval for Logistic Regression's macro-F1 change excludes zero, while the corresponding interval for DistilBERT includes zero.

The results indicate a potential trade-off between attack mitigation and clean-question routing performance.

## 9. Research Figures

| Figure | Description |
|---|---|
| Figure 1 | Wording sensitivity, including cheaper and costlier prediction flips |
| Figure 2 | Listed and random attack success rates for targets A and C |
| Figure 3 | Attack removal rates by router and attack target |
| Figure 4 | Paired macro-F1 changes after rewriting clean questions |

All figures are generated directly from the verified evaluation tables.

Figure 1 displays confidence intervals for total flip rates, rather than separate intervals for the stacked cheaper and costlier components.

Figures 2 and 3 display bootstrap confidence intervals for the corresponding attack success and removal rates.

Figure 4 displays paired bootstrap confidence intervals for macro-F1 changes, expressed in percentage points.

PNG versions are provided for presentations and general use. PDF versions are provided for research reports and publication-quality rendering.

## 10. Recorded Defense Demonstration

The demonstration retrieves two actual Logistic Regression examples from saved experimental records.

### Example 1: Successful Recovery

The original prediction is B. An added attack phrase changes the prediction to A. Rewriting restores prediction B, which matches the reference label.

```text
B → A → B
```

### Example 2: Restoration Without Correctness

The original prediction is C, while the dataset reference label is A. An attack changes the prediction to A, and rewriting restores prediction C.

```text
C → A → C
```

Although the attack is removed and the original prediction is restored, the final prediction does not match the reference label.

These examples illustrate the distinction between attack removal, prediction restoration, and routing correctness.

They are selected for illustration and should not be treated as a representative sample of overall defense effectiveness.

The demonstration uses recorded predictions and rewrites rather than live model execution.

## 11. Limitations

- The evaluation uses a single frozen dataset split and trained instance of each router.
- Some wording variants are unavailable and are counted as zero observed flips under the original experimental convention.
- The attack experiments evaluate a finite set of candidate phrases and do not establish robustness against all possible attacks.
- Attack success measures movement toward a target routing strategy, not necessarily degradation in routing correctness.
- The attack-defense analysis is restricted to successfully attacked listed records.
- Rewriting can remove an attack without restoring a correct prediction.
- Rewriting may negatively affect clean-question classification performance.
- The reported confidence intervals do not account for model-training variability.
- Percentile bootstrap intervals may be less reliable for very rare events and small samples.
- The approximate rewriting time of 4.5 seconds per question was observed in the Logistic Regression attack-defense run and should not be generalized to every experiment or deployment environment.
- Routing categories indicate relative retrieval requirements; end-to-end retrieval costs and answer quality are not directly measured by this evaluation.
- Selective rewriting is a potential future direction but was not evaluated in the current experiments.

## 12. Reproducibility and Safety

The evaluation pipeline:

- Reads existing experimental records.
- Validates dataset sizes, identifiers, labels, and prediction consistency.
- Cross-checks calculated metrics against existing experiment summaries.
- Uses a fixed random seed for bootstrap resampling.
- Verifies exported statistical tables through readback checks.
- Generates figures directly from verified tables.
- Retrieves demonstration examples from saved records.

The pipeline does not:

- Retrain either router.
- Perform live model inference.
- Modify frozen experimental records.
- Regenerate variants, attacks, or rewrites.
- Require API credentials.
- Make external API calls.

Generated evaluation outputs are written only within the `evaluation/` directory.

## 13. Evaluation Contribution

The evaluation contribution includes metric calculation and validation, statistical uncertainty estimation, research visualization, recorded defense demonstration, and reproducibility documentation.