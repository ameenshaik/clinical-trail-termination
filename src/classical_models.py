"""
CS 6140 Project - Predicting Early Termination of Clinical Trials
Step 3: Classical models with stratified 5-fold cross-validation.

Models
  logreg      Logistic regression (L1 / L2)
  linear_svm  Linear SVM on the full training set
  rbf_svm     RBF-kernel SVM on a stratified subsample (kernel SVMs are slow on big data)
  rf          Random forest
  hgb         Histogram gradient boosting (scikit-learn)

For each model
  1. Grid search over hyperparameters with stratified 5-fold CV on the TRAIN set,
     scored by PR-AUC (good for imbalanced data); ROC-AUC is recorded too.
     class_weight (None vs. balanced) is part of every grid -> imbalance comparison.
  2. Out-of-fold scores of the best model pick the decision threshold (max F1),
     so the test set is never used for any choice.
  3. The best model is evaluated once on the held-out test set (2016-2019).

Outputs
  results/cv_<model><tag>.csv          every hyperparameter setting with CV scores
  results/test_metrics_classical<tag>.csv  test metrics of each best model
  data/predictions/<model><tag>.npz    test-set scores (for evaluate.py)
  data/models/<model><tag>.joblib      fitted best models

Usage (from the repo root)
  python src/classical_models.py                       # all models, main setting
  python src/classical_models.py --models logreg rf    # only some models
  python src/classical_models.py --quick               # fast smoke test on a subsample
  python src/classical_models.py --data data/processed_with_enrollment --tag _with_enrollment
"""

import argparse
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.svm import SVC, LinearSVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import best_f1_threshold, compute_metrics  # noqa: E402

SEED = 42
RBF_SUBSAMPLE = 10_000   # training rows used for the RBF-kernel SVM


def model_specs(quick):
    """(estimator, hyperparameter grid) for each model."""
    cw = [None, "balanced"]
    specs = {
        "logreg": (
            LogisticRegression(solver="liblinear", max_iter=2000, random_state=SEED),
            # l1_ratio=1 -> L1 penalty, l1_ratio=0 -> L2 penalty (newer scikit-learn API)
            {"C": [0.001, 0.01, 0.1, 1, 10], "l1_ratio": [1.0, 0.0], "class_weight": cw},
        ),
        "linear_svm": (
            LinearSVC(dual="auto", max_iter=5000, random_state=SEED),
            {"C": [0.001, 0.01, 0.1, 1], "class_weight": cw},
        ),
        "rbf_svm": (
            SVC(kernel="rbf", cache_size=1000, random_state=SEED),
            {"C": [0.1, 1, 10], "gamma": ["scale", 0.01], "class_weight": cw},
        ),
        "rf": (
            RandomForestClassifier(n_jobs=-1, random_state=SEED),
            {"n_estimators": [100, 300], "max_depth": [10, 20, None],
             "min_samples_leaf": [2], "class_weight": [None, "balanced_subsample"]},
        ),
        "hgb": (
            HistGradientBoostingClassifier(early_stopping=False, random_state=SEED),
            {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [31, 63],
             "max_iter": [200, 400], "class_weight": cw},
        ),
    }
    if quick:  # tiny grids for a fast end-to-end check
        specs["logreg"][1].update({"C": [0.1, 1]})
        specs["linear_svm"][1].update({"C": [0.1]})
        specs["rbf_svm"][1].update({"C": [1], "gamma": ["scale"]})
        specs["rf"][1].update({"n_estimators": [50], "max_depth": [10]})
        specs["hgb"][1].update({"learning_rate": [0.1], "max_leaf_nodes": [31], "max_iter": [50]})
    return specs


def scores_of(model, X):
    """Continuous 'terminated' score: probability if available, else decision value."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def stratified_subsample(X, y, n, seed=SEED):
    if n >= len(y):
        return X, y
    rng = np.random.default_rng(seed)
    idx = []
    for cls in np.unique(y):
        cls_idx = np.flatnonzero(y == cls)
        k = int(round(n * len(cls_idx) / len(y)))
        idx.append(rng.choice(cls_idx, size=k, replace=False))
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _with_enrollment")
    ap.add_argument("--models", nargs="+", default=["logreg", "linear_svm", "rbf_svm", "rf", "hgb"])
    ap.add_argument("--quick", action="store_true", help="small grids + 20k-row subsample")
    args = ap.parse_args()

    for d in ["results", "data/predictions", "data/models"]:
        os.makedirs(d, exist_ok=True)

    data = np.load(os.path.join(args.data, "data.npz"), allow_pickle=True)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    if args.quick:
        X_train, y_train = stratified_subsample(X_train, y_train, 20_000)
    print(f"Train {X_train.shape}, test {X_test.shape}, "
          f"terminated: {y_train.mean():.1%} train / {y_test.mean():.1%} test\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    specs = model_specs(args.quick)
    rows = []

    for name in args.models:
        estimator, grid = specs[name]
        Xtr, ytr = (stratified_subsample(X_train, y_train, RBF_SUBSAMPLE)
                    if name == "rbf_svm" else (X_train, y_train))
        n_settings = int(np.prod([len(v) for v in grid.values()]))
        print(f"=== {name}: {n_settings} settings x 5 folds on {len(ytr):,} rows ===")
        t0 = time.time()

        search = GridSearchCV(
            estimator, grid, cv=cv, refit="pr_auc", return_train_score=False,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            n_jobs=1 if name in ("rf", "hgb") else -1,   # these already use all cores
        )
        search.fit(Xtr, ytr)

        # Save every hyperparameter setting (for the hyperparameter-effect plots).
        cvres = pd.DataFrame(search.cv_results_)
        keep = [c for c in cvres.columns if c.startswith("param_")] + [
            "mean_test_pr_auc", "std_test_pr_auc", "mean_test_roc_auc", "std_test_roc_auc",
            "mean_fit_time", "rank_test_pr_auc"]
        cvres[keep].sort_values("rank_test_pr_auc").to_csv(
            f"results/cv_{name}{args.tag}.csv", index=False)

        best = search.best_estimator_
        print(f"best params: {search.best_params_}")
        print(f"CV PR-AUC {search.best_score_:.3f}  "
              f"ROC-AUC {cvres.loc[search.best_index_, 'mean_test_roc_auc']:.3f}")

        # Threshold from out-of-fold training scores (no test-set peeking).
        method = "predict_proba" if hasattr(best, "predict_proba") else "decision_function"
        oof = cross_val_predict(best, Xtr, ytr, cv=cv, method=method,
                                n_jobs=1 if name in ("rf", "hgb") else -1)
        oof = oof[:, 1] if oof.ndim == 2 else oof
        threshold = best_f1_threshold(ytr, oof)

        # One final evaluation on the held-out test years.
        test_scores = scores_of(best, X_test)
        m = compute_metrics(y_test, test_scores, threshold)
        m.update({"model": name, "best_params": str(search.best_params_),
                  "cv_pr_auc": search.best_score_,
                  "train_rows": len(ytr), "minutes": (time.time() - t0) / 60})
        rows.append(m)
        print(f"TEST  PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  "
              f"F1 {m['f1']:.3f}  BalAcc {m['balanced_accuracy']:.3f}  "
              f"Recall@top20% {m['recall_at_top20']:.3f}  ({m['minutes']:.1f} min)\n")

        np.savez_compressed(f"data/predictions/{name}{args.tag}.npz",
                            scores=test_scores, y_test=y_test, threshold=threshold)
        joblib.dump(best, f"data/models/{name}{args.tag}.joblib")

    # Merge with any earlier runs so models can be run one at a time.
    out = f"results/test_metrics_classical{args.tag}.csv"
    new = pd.DataFrame(rows)
    if os.path.exists(out) and not args.quick:
        old = pd.read_csv(out)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    cols = ["model", "pr_auc", "roc_auc", "f1", "balanced_accuracy", "precision", "recall",
            "recall_at_top20", "threshold", "cv_pr_auc", "best_params", "train_rows", "minutes"]
    new[cols].to_csv(out, index=False)
    print("================ TEST RESULTS ================")
    print(new[cols[:8]].round(3).to_string(index=False))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()