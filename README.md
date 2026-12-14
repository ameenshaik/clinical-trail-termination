# Predicting Early Termination of Clinical Trials

CS 6140 Machine Learning (Fall 2026), Northeastern University, Khoury College

**Team:** Ameen Shaik (002534243), Mohana Harshita Rangubhotla (002523567)

## Overview

We predict whether an interventional clinical trial will end as **Completed** or
**Terminated**, using only information available when the trial is registered
(design, scale, sponsor, intervention, eligibility). We compare six classifiers,
logistic regression, linear SVM, RBF-kernel SVM, random forest, gradient boosting and a
PyTorch deep neural network, with hyperparameters tuned by stratified 5-fold
cross-validation and a time-based test set. A leakage ablation shows how much one
post-registration field (enrollment) inflates every model. Bootstrap confidence
intervals, a year-by-year breakdown, calibration and subgroup analyses check how far
the results can be trusted.

## Main results (test set: trials started 2016–2019)

| Model | PR-AUC [95% CI] | ROC-AUC | F1 | Bal. acc. | Recall@top20% |
|---|---|---|---|---|---|
| Logistic regression | 0.227 [0.219, 0.236] | 0.705 | 0.295 | 0.610 | 0.424 |
| Linear SVM | 0.228 [0.221, 0.237] | 0.707 | 0.307 | 0.625 | 0.426 |
| RBF SVM (10k subsample) | 0.218 [0.211, 0.226] | 0.702 | 0.301 | 0.622 | 0.415 |
| Random forest | **0.245** [0.236, 0.255] | 0.716 | **0.319** | **0.646** | 0.439 |
| Gradient boosting | 0.241 [0.234, 0.251] | **0.720** | **0.319** | 0.634 | **0.442** |
| DNN (PyTorch MLP) | 0.237 [0.229, 0.245] | **0.720** | 0.314 | 0.627 | 0.437 |
| Random baseline | 0.114 | 0.500 | | | 0.200 |

These numbers come from `src/classical_models.py` and `src/dnn.py` (steps 3–4 below),
which share one CV setup, one threshold rule and one metrics module. F1 and balanced
accuracy use the max-F1 threshold chosen on out-of-fold training scores. The 95% CIs
come from 1,000 paired bootstrap resamples of the test set (`src/analysis.py`).
Selected settings: logistic regression C=1, L1, unweighted; linear SVM C=0.01,
unweighted; RBF SVM C=1, γ=0.01, balanced; random forest 300 trees, depth 20,
unweighted; gradient boosting learning rate 0.05, 200 iterations, 63 leaf nodes,
unweighted; DNN hidden layers 256-128-64, lr 1e-4, dropout 0.2, batch 512, balanced.
Bold marks the best value in each column; ties at three decimals are both bold.

**Are the differences real?** The bootstrap gives the PR-AUC gap between random forest
and each other model:
- Random forest is significantly better than logistic regression, both SVMs and the DNN,
  but the gaps are small (0.008–0.026).
- Random forest and gradient boosting are statistically tied: the gap is 0.003, with a 95% CI
  of [−0.002, 0.008].

Tree ensembles help a little. Mostly, all six models land within 0.03 PR-AUC, which
suggests the registration-time features, not the model, set the ceiling. Ranking the
riskiest 20% of test trials finds about 44% of the trials that were later terminated,
about 2.2× random. See `results/tables/bootstrap_ci.md`.

**Stable over time.**
- Test PR-AUC is slightly *higher* than CV PR-AUC on 2005–2015 for every model (e.g.
  random forest 0.231 CV → 0.245 test).
- Year by year, PR-AUC rises from 2016 to 2019 (random forest 0.218 → 0.267), but the
  termination rate rises too (10.3% → 12.4%), so the lift over random stays about 2.1×.
- ROC-AUC is flat (0.695–0.731) across all four years for every model.

We see no decline on later trials. See `results/tables/by_year.md` and
`results/figures/by_year.png`.

**Calibration.** The scores rank trials well, but they are not all usable as
probabilities:
- Random forest and gradient boosting are reasonably well calibrated. Their Brier score
  is 0.094, vs. 0.101 for always predicting the base rate.
- Logistic regression predicts slightly too low: its mean prediction is 0.085, while the
  observed termination rate is 0.114.
- The DNN's probabilities are strongly inflated (mean 0.37, Brier 0.175), because it was
  trained with class weighting. Its ranking metrics are unaffected, but its probabilities
  would need recalibration (e.g. Platt scaling) before they could be read as a risk.

See `results/figures/calibration.png`.

**Subgroups.**
- The models are most useful where terminations are common. For Phase 1/2 trials,
  random forest PR-AUC is 0.42 vs. 0.25 random. For industry-sponsored trials it is
  0.29 vs. 0.14 random.
- They are weakest for trials with no phase recorded (59% of the test set, mostly
  device, behavioral and other non-drug studies; only 6% involve a drug): PR-AUC about 0.15 vs. 0.08 random.

See `results/tables/subgroups.md`.

**Leakage ablation.** Adding enrollment (which ClinicalTrials.gov overwrites with the
actual count after a trial ends) roughly doubles PR-AUC for every model, e.g. random
forest 0.245 → 0.481, gradient boosting 0.241 → 0.489 and DNN 0.237 → 0.489, and
raises ROC-AUC by about 0.10. See `results/tables/leakage_ablation.md`.

**Top features** (random forest, permutation importance): eligibility-criteria length,
number of sites, combined Phase 1/2, minimum age, FDA-regulated drug.

## Data

Source: [AACT](https://aact.ctti-clinicaltrials.org), a public PostgreSQL copy of
ClinicalTrials.gov. Snapshot: **October 31, 2026**. Cohort: interventional trials
that started 2005–2019 and ended as Completed or Terminated.

| | Completed (0) | Terminated (1) | Total |
|---|---|---|---|
| Train (start 2005–2015) | 109,752 | 14,222 | 123,974 |
| Test (start 2016–2019) | 55,896 | 7,165 | 63,061 |
| **All** | **165,648** | **21,387** | **187,035** |

22 raw features (12 categorical, 10 numeric) become **84 features** after one-hot
encoding and missing-value indicators. The data is not stored in this repository;
step 1 below rebuilds it.

## Setup

Requires Python 3.10+ and a free AACT account.

```bash
git clone https://github.com/ameenshaik/clinical-trail-termination.git
cd clinical-trail-termination
pip install -r requirements.txt
```

Set your AACT credentials as environment variables (never commit them):

```bash
# macOS / Linux
export AACT_USER="your_username"
export AACT_PASSWORD="your_password"
```

```powershell
# Windows PowerShell
$env:AACT_USER="your_username"
$env:AACT_PASSWORD="your_password"
```

## Reproduce the results

Run every command from the repository root, in this order. Times are for a
MacBook Air (CPU only).

```bash
# 1. Build the cohort from AACT -> data/cohort.csv               (~2 min)
python src/build_cohort.py

# 2. Encode, scale and split -> data/processed/                  (<1 min)
python src/preprocess.py
python src/preprocess.py --with-enrollment     # leakage-ablation data

# 3. Classical models with 5-fold CV tuning                      (~14 min)
python src/classical_models.py

# 4. PyTorch DNN with 5-fold CV tuning                           (~8 min)
python src/dnn.py

# 5. Leakage ablation: same models with enrollment added         (~22 min)
python src/classical_models.py --data data/processed_with_enrollment --tag _with_enrollment
python src/dnn.py --data data/processed_with_enrollment --tag _with_enrollment

# 6. Final tables and figures                                    (~3 min)
python src/evaluate.py --permutation
python src/analysis.py          # bootstrap CIs, by year, calibration, subgroups (~3 min)
```

Additional per-model analyses (logistic regression from scratch, model-specific
plots):

```bash
python src/logreg_scratch.py   # NumPy SGD logistic regression, checked against scikit-learn
python src/train_logreg.py     # coefficients, CV-vs-C plot, confusion matrix
python src/train_svm.py        # linear, polynomial and RBF kernels
```

These scripts are separate, deeper analyses and are **not** the source of the main
table. They tune on smaller subsamples for speed, so their selected settings can
differ from the main pipeline while the test scores stay very close:

| Script | Tuning data | Selected setting | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|
| `logreg_scratch.py` | 80/20 split of train years | L2, λ = 0 | 0.227 | 0.706 |
| `train_logreg.py` | 30k-trial subsample | L2, C = 0.1, unweighted | 0.226 | 0.705 |
| `train_svm.py` | 10k tune / 20k train | RBF, C = 10, γ = 0.001, balanced | 0.217 | 0.704 |

- **Kernel comparison:** `train_svm.py` treats the kernel (linear, degree-2 polynomial,
  RBF) as a hyperparameter. RBF and linear are within 0.002 CV PR-AUC of each other.
- **Why accuracy is not reported:** at the default 0.5 threshold the from-scratch model
  finds only 0.2% of terminated trials (recall 0.002). Its error rate (0.1135) equals
  that of always predicting "Completed". Its ranking is still as good as scikit-learn's
  (same PR-AUC and ROC-AUC). This is why we pick thresholds by F1 and report
  imbalance-aware metrics.

Random seeds are fixed (42), so reruns give the same numbers up to small
differences across library versions.

## Repository structure

```
src/
  build_cohort.py       AACT query -> data/cohort.csv (only registration-time features)
  preprocess.py         one-hot encoding, log/standard scaling, time-based split
  metrics.py            shared metrics and F1-threshold selection, used by every model
  classical_models.py   logistic regression, linear SVM, RBF SVM, random forest, gradient boosting
  dnn.py                PyTorch MLP, one-at-a-time hyperparameter search
  evaluate.py           comparison tables, ROC/PR curves, ablation, hyperparameters, importance
  analysis.py           bootstrap CIs, year-by-year results, calibration, subgroup analysis
  logreg_scratch.py     logistic regression from scratch (minibatch SGD)
  train_logreg.py       detailed logistic regression analysis
  train_svm.py          detailed SVM analysis (linear, poly, RBF)
results/
  tables/               main_results, leakage_ablation, feature_importance, bootstrap_ci,
                        by_year, calibration, subgroups (CSV + Markdown)
  figures/              roc_pr_curves, leakage_ablation, hyperparameters, feature_importance,
                        by_year, calibration
  cv_*.csv              cross-validation score of every hyperparameter setting
  test_metrics_*.csv    test-set metrics of each tuned model
  logreg/ svm/ logreg_scratch/   per-model analyses
docs/                   proposal (LaTeX) and pitch slides
data/                   local data, models and predictions (ignored by git)
```

## Methodology notes

- **No leakage:** features recorded after a trial ends (why stopped, completion
  dates, results, last update, actual enrollment) are excluded from the main models.
- **No test-set peeking:** all preprocessing is fit on training years only;
  hyperparameters and decision thresholds are chosen from cross-validation on the
  training years; each tuned model is evaluated once on the test years.
- **Imbalance:** about 11% of trials are terminated, so models are compared with
  PR-AUC, ROC-AUC, F1, balanced accuracy and recall at the top 20% of predicted risk;
  class-weighted and unweighted training are both part of every search.
- **RBF SVM** is trained on a stratified 10,000-trial subsample because kernel SVMs
  scale poorly with sample size.
- **DNN search** is one-at-a-time (hidden layers → learning rate → dropout → batch size
  → class weight) rather than a full grid. Width and depth are tuned together through
  the hidden-layer options (64; 128-64; 256-128-64; 256-256-256).
- **Missing values:** FDA-regulation flags are missing for older registrations. Missing
  categorical values are kept as their own "MISSING" category, and missing numeric values
  are median-imputed with an added indicator column.

## Limitations and not done

- **Text features (proposal stretch goal) were not implemented.**
  `build_cohort.py --text` can download brief summaries, but no model uses them yet.
- Predictive power from registration-time information is modest (PR-AUC ≈ 0.24 vs.
  0.11 random). The models are useful for ranking trials by risk, not for confident
  individual predictions.
- Distribution shift was checked within the 2016–2019 test years. Trials that started
  after 2019 were excluded (many have not ended yet), so performance on today's
  registrations is untested.
- Gradient boosting was tuned on a small grid (16 settings). Its selected leaf count
  (63) is the largest value tried, and in the enrollment ablation it also picked the
  largest iteration count (400). A wider grid might gain a little more, but the
  bootstrap suggests the ceiling is close.