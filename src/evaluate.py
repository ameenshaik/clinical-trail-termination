"""
CS 6140 Project - Predicting Early Termination of Clinical Trials
Step 5: Final tables and figures for the report.

Reads what the model scripts saved and produces:
  results/tables/main_results.csv / .md     test metrics of all 6 models (no enrollment)
  results/tables/leakage_ablation.csv / .md main vs. with-enrollment, per model
  results/figures/roc_pr_curves.png         ROC and precision-recall curves, all models
  results/figures/leakage_ablation.png      PR-AUC and ROC-AUC with vs. without enrollment
  results/figures/hyperparameters.png       CV PR-AUC vs. each tuned hyperparameter
  results/figures/feature_importance.png    random forest: top features

Usage (from the repo root, after classical_models.py and dnn.py have run
for both settings)
  python src/evaluate.py
  python src/evaluate.py --permutation   # slower, more reliable feature importance
"""

import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

MODELS = ["logreg", "linear_svm", "rbf_svm", "rf", "hgb", "dnn"]
NAMES = {"logreg": "Logistic regression", "linear_svm": "Linear SVM",
         "rbf_svm": "RBF SVM", "rf": "Random forest", "hgb": "Gradient boosting",
         "dnn": "DNN (MLP)"}
# Validated categorical palette (fixed order, colorblind-checked); line styles
# give a second, non-color cue.
COLORS = {"logreg": "#257de0", "linear_svm": "#f47230", "rbf_svm": "#00b894",
          "rf": "#f2a600", "dnn": "#ee7fac", "hgb": "#008a17"}
STYLES = {"logreg": "-", "linear_svm": "--", "rbf_svm": ":", "rf": "-.",
          "hgb": (0, (5, 1, 1, 1, 1, 1)), "dnn": "-"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
METRIC_COLS = ["pr_auc", "roc_auc", "f1", "balanced_accuracy", "precision", "recall",
               "recall_at_top20"]
METRIC_NAMES = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1",
                "balanced_accuracy": "Bal. acc.", "precision": "Precision",
                "recall": "Recall", "recall_at_top20": "Recall@top20%"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ------------------------------------------------------------------ tables
def load_metrics(tag):
    parts = []
    for f in [f"results/test_metrics_classical{tag}.csv", f"results/test_metrics_dnn{tag}.csv"]:
        if os.path.exists(f):
            parts.append(pd.read_csv(f))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df = df[df["model"].isin(MODELS)].set_index("model").reindex(
        [m for m in MODELS if m in set(df["model"])])
    return df


def to_markdown(df, bold_best=True):
    """Small markdown writer (no extra dependency). Bold = best in column."""
    cols = list(df.columns)
    lines = ["| Model | " + " | ".join(cols) + " |",
             "|---|" + "---|" * len(cols)]
    best = {c: df[c].max() for c in cols} if bold_best else {}
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            s = f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)
            cells.append(f"**{s}**" if bold_best and v == best[c] else s)
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_tables(main, leak, y_rate, out):
    t = main[METRIC_COLS].rename(index=NAMES, columns=METRIC_NAMES)
    t.round(4).to_csv(f"{out}/main_results.csv")
    with open(f"{out}/main_results.md", "w") as f:
        f.write(to_markdown(t))
        f.write(f"\nRandom baseline: PR-AUC = {y_rate:.3f}, ROC-AUC = 0.500, "
                f"Recall@top20% = 0.200.\n")

    if leak.empty:
        return None
    rows = []
    for m in main.index.intersection(leak.index):
        for metric in ["pr_auc", "roc_auc", "recall_at_top20"]:
            a, b = main.loc[m, metric], leak.loc[m, metric]
            rows.append({"Model": NAMES[m], "Metric": METRIC_NAMES[metric],
                         "Without enrollment": a, "With enrollment": b,
                         "Change": b - a})
    ab = pd.DataFrame(rows)
    ab.round(4).to_csv(f"{out}/leakage_ablation.csv", index=False)
    wide = ab.pivot(index="Model", columns="Metric",
                    values=["Without enrollment", "With enrollment"])
    wide.columns = [f"{metric} ({setting.split()[0].lower()})" for setting, metric in wide.columns]
    wide = wide.reindex([NAMES[m] for m in MODELS if NAMES[m] in wide.index])
    with open(f"{out}/leakage_ablation.md", "w") as f:
        f.write(to_markdown(wide, bold_best=False))
    return ab


# ------------------------------------------------------------------ figures
def load_predictions(tag):
    preds = {}
    for m in MODELS:
        f = f"data/predictions/{m}{tag}.npz"
        if os.path.exists(f):
            d = np.load(f)
            preds[m] = (d["y_test"], d["scores"])
    return preds


def fig_curves(preds, main, y_rate, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))
    for m, (y, s) in preds.items():
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        label = f"{NAMES[m]}"
        kw = dict(color=COLORS[m], linestyle=STYLES[m], linewidth=2)
        ax1.plot(fpr, tpr, label=f"{label} ({main.loc[m, 'roc_auc']:.3f})", **kw)
        ax2.plot(rec, prec, label=f"{label} ({main.loc[m, 'pr_auc']:.3f})", **kw)
    ax1.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax1.text(0.62, 0.55, "random", color=MUTED, rotation=36, fontsize=9)
    ax2.axhline(y_rate, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax2.text(0.02, y_rate - 0.04, f"random ({y_rate:.3f})", color=MUTED, ha="left", fontsize=9)
    ax1.set(title="ROC curve (test set, 2016–2019)", xlabel="False positive rate",
            ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    ax2.set(title="Precision–recall curve (test set)", xlabel="Recall",
            ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    ax1.legend(title="ROC-AUC", loc="lower right", fontsize=9, title_fontsize=9)
    ax2.legend(title="PR-AUC", loc="upper right", fontsize=9, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ablation(main, leak, y_rate, path):
    models = [m for m in MODELS if m in main.index and m in leak.index]
    y = np.arange(len(models))
    h = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, metric, base, title in [(axes[0], "pr_auc", y_rate, "PR-AUC"),
                                    (axes[1], "roc_auc", 0.5, "ROC-AUC")]:
        a = main.loc[models, metric].to_numpy()
        b = leak.loc[models, metric].to_numpy()
        ax.barh(y - h / 2 - 0.01, a, height=h, color="#257de0", label="Without enrollment (main)")
        ax.barh(y + h / 2 + 0.01, b, height=h, color="#f47230", label="With enrollment (leaky)")
        for yi, v in zip(y - h / 2, a):
            ax.text(v + 0.005, yi - 0.01, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
        for yi, v in zip(y + h / 2, b):
            ax.text(v + 0.005, yi + 0.01, f"{v:.3f}", va="center", fontsize=8.5, color=INK)
        ax.axvline(base, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
        ax.text(base, len(models) - 0.45, " random", color=MUTED, fontsize=8.5, va="bottom")
        ax.set_title(title)
        ax.set_xlim(0 if metric == "pr_auc" else 0.45, max(b) * 1.15 if metric == "pr_auc" else 0.9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [NAMES[m] for m in models])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def classical_param_curve(model, param):
    """Best CV PR-AUC for each value of `param` (maximized over the other settings)."""
    f = f"results/cv_{model}.csv"
    if not os.path.exists(f):
        return None
    cv = pd.read_csv(f)
    col = f"param_{param}"
    if col not in cv.columns:
        return None
    cv[col] = cv[col].astype(object).where(cv[col].notna(), "None").astype(str)
    best = cv.loc[cv.groupby(col)["mean_test_pr_auc"].idxmax()]
    try:  # numeric order when possible
        best = best.assign(_k=best[col].astype(float)).sort_values("_k")
    except ValueError:
        best = best.sort_values(col)
    return best[col].tolist(), best["mean_test_pr_auc"].to_numpy(), best["std_test_pr_auc"].to_numpy()


def penalty_curve():
    """L1 vs. L2 for logistic regression; reads old (penalty) or new (l1_ratio) CV files."""
    r = classical_param_curve("logreg", "l1_ratio")
    if r is not None:
        labels, mean, std = r
        labels = ["L1" if float(l) == 1.0 else "L2" if float(l) == 0.0 else l for l in labels]
        return labels, mean, std
    return classical_param_curve("logreg", "penalty")


def dnn_param_curve(stage):
    f = "results/cv_dnn.csv"
    if not os.path.exists(f):
        return None
    cv = pd.read_csv(f)
    s = cv[cv["stage"] == stage]
    if s.empty:
        return None
    return s["value"].astype(object).where(s["value"].notna(), "None").astype(str).tolist(), s["pr_auc"].to_numpy(), s["pr_auc_std"].to_numpy()


def fig_hyperparams(path):
    panels = [
        ("logreg", "C", "Logistic regression: C", classical_param_curve("logreg", "C")),
        ("logreg", "l1_ratio", "Logistic regression: penalty", penalty_curve()),
        ("linear_svm", "C", "Linear SVM: C", classical_param_curve("linear_svm", "C")),
        ("rbf_svm", "C", "RBF SVM: C", classical_param_curve("rbf_svm", "C")),
        ("rf", "max_depth", "Random forest: max depth", classical_param_curve("rf", "max_depth")),
        ("rf", "class_weight", "Random forest: class weight", classical_param_curve("rf", "class_weight")),
        ("hgb", "learning_rate", "Gradient boosting: learning rate", classical_param_curve("hgb", "learning_rate")),
        ("hgb", "max_leaf_nodes", "Gradient boosting: max leaf nodes", classical_param_curve("hgb", "max_leaf_nodes")),
        ("dnn", "hidden", "DNN: hidden layers", dnn_param_curve("hidden")),
        ("dnn", "lr", "DNN: learning rate", dnn_param_curve("lr")),
        ("dnn", "dropout", "DNN: dropout", dnn_param_curve("dropout")),
        ("dnn", "batch_size", "DNN: batch size", dnn_param_curve("batch_size")),
        ("dnn", "class_weight", "DNN: class weight", dnn_param_curve("class_weight")),
    ]
    panels = [p for p in panels if p[3] is not None]
    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (model, _, title, (labels, mean, std)) in zip(axes, panels):
        x = np.arange(len(labels))
        best = int(np.argmax(mean))
        ax.errorbar(x, mean, yerr=std, color=COLORS[model], linewidth=2, marker="o",
                    markersize=6, capsize=3, elinewidth=1)
        ax.plot(x[best], mean[best], marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.5)
        short = [l.replace("[", "").replace("]", "").replace(", ", "-") for l in labels]
        ax.set_xticks(x, short, fontsize=8.5, rotation=20 if max(map(len, short)) > 7 else 0)
        ax.set_title(title, fontsize=10)
        ax.margins(x=0.15)
        ax.grid(axis="x", visible=False)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    for ax in axes[::ncols]:
        if ax.get_visible():
            ax.set_ylabel("CV PR-AUC (mean ± SD)")
    fig.suptitle("Effect of each hyperparameter (stratified 5-fold CV on 2005–2015 trials; "
                 "circled = selected)", fontsize=11, y=1.01)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def pretty_feature(name):
    for pre in ["cat__", "count__", "num__", "flags__"]:
        name = name.replace(pre, "")
    name = name.replace("missingindicator_", "missing: ")
    return name.replace("_", " ")


def fig_importance(path, permutation, top=15):
    model_f, data_f = "data/models/rf.joblib", "data/processed/data.npz"
    names_f = "data/processed/feature_names.json"
    if not all(os.path.exists(f) for f in [model_f, data_f, names_f]):
        print("  (skipping feature importance: random forest model or data not found)")
        return None
    rf = joblib.load(model_f)
    names = json.load(open(names_f))
    if permutation:
        from sklearn.inspection import permutation_importance
        d = np.load(data_f, allow_pickle=True)
        rng = np.random.default_rng(42)
        idx = rng.choice(len(d["y_test"]), size=min(15_000, len(d["y_test"])), replace=False)
        r = permutation_importance(rf, d["X_test"][idx], d["y_test"][idx],
                                   scoring="average_precision", n_repeats=3,
                                   random_state=42, n_jobs=1)  # the forest itself already uses all cores
        imp, err = r.importances_mean, r.importances_std
        xlabel, kind = "Drop in test PR-AUC when shuffled", "permutation"
    else:
        imp = rf.feature_importances_
        err = np.std([t.feature_importances_ for t in rf.estimators_], axis=0)
        xlabel, kind = "Mean decrease in impurity", "impurity"
    order = np.argsort(imp)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.34 * top + 1.2))
    ax.barh(np.arange(len(order)), imp[order], xerr=err[order], height=0.6,
            color=COLORS["rf"], error_kw={"elinewidth": 1, "ecolor": MUTED})
    ax.set_yticks(np.arange(len(order)), [pretty_feature(names[i]) for i in order], fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(f"Random forest: top {top} features ({kind} importance)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return pd.DataFrame({"feature": [names[i] for i in order[::-1]],
                         "importance": imp[order[::-1]]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--permutation", action="store_true",
                    help="permutation importance on 15k test trials (a few minutes)")
    args = ap.parse_args()
    tdir, fdir = "results/tables", "results/figures"
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)

    main_m, leak_m = load_metrics(""), load_metrics("_with_enrollment")
    if main_m.empty:
        raise SystemExit("No results found. Run classical_models.py and dnn.py first.")
    preds = load_predictions("")
    y_rate = float(np.mean(next(iter(preds.values()))[0])) if preds else 0.114

    print("Tables...")
    write_tables(main_m, leak_m, y_rate, tdir)
    print("ROC / PR curves...")
    fig_curves(preds, main_m, y_rate, f"{fdir}/roc_pr_curves.png")
    if not leak_m.empty:
        print("Leakage ablation...")
        fig_ablation(main_m, leak_m, y_rate, f"{fdir}/leakage_ablation.png")
    print("Hyperparameter effects...")
    fig_hyperparams(f"{fdir}/hyperparameters.png")
    print("Feature importance...")
    imp = fig_importance(f"{fdir}/feature_importance.png", args.permutation)
    if imp is not None:
        imp.to_csv(f"{tdir}/feature_importance.csv", index=False)

    print("\n================ MAIN RESULTS (test set, no enrollment) ================")
    print(main_m[METRIC_COLS].rename(index=NAMES, columns=METRIC_NAMES).round(3).to_string())
    if imp is not None:
        print("\nTop 5 features:", ", ".join(pretty_feature(f) for f in imp["feature"][:5]))
    print(f"\nSaved tables to {tdir}/ and figures to {fdir}/")


if __name__ == "__main__":
    main()