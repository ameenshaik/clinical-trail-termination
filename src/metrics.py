"""
Evaluation helpers shared by classical_models.py and dnn.py.

Keeping the scoring code in one place guarantees that every model is
evaluated with identical metrics and thresholding rules.

Convention: `scores` are continuous model outputs (e.g. predicted
probabilities) where a higher value means "more likely to be terminated".
"""

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)


def best_f1_threshold(y_true, scores):
    """Return the decision threshold that maximizes F1.

    Choose the threshold on out-of-fold training scores and then apply it
    unchanged to the test set. Tuning it on test data leaks information
    and inflates the reported results.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # Clip the denominator to avoid division by zero when P = R = 0.
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision/recall have one more entry than thresholds (the final
    # P=1, R=0 point has no threshold), so drop it before taking argmax.
    return float(thresholds[np.argmax(f1[:-1])])


def recall_at_top(y_true, scores, fraction=0.20):
    """Fraction of all terminated trials found in the top `fraction` of
    trials when ranked by predicted risk.

    Models a reviewer who can only inspect a limited share of trials.
    A random ranking scores about `fraction`; higher is better.
    """
    k = max(1, int(round(fraction * len(scores))))
    top = np.argsort(-scores)[:k]  # indices of the k highest-risk trials
    return float(np.asarray(y_true)[top].sum() / max(1, np.sum(y_true)))


def compute_metrics(y_true, scores, threshold):
    """Compute every metric reported in the project.

    roc_auc, pr_auc and recall_at_top20 use the raw scores (ranking
    quality). f1, balanced_accuracy, precision and recall use hard labels
    obtained by applying `threshold` to the scores.
    """
    y_pred = (scores >= threshold).astype(int)
    return {
        # Threshold-free ranking metrics.
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "recall_at_top20": recall_at_top(y_true, scores, 0.20),
        # Threshold-dependent classification metrics. zero_division=0
        # reports 0 instead of warning when no positives are predicted.
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "threshold": threshold,
    }
