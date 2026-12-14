"""
CS 6140 Project - Predicting Early Termination of Clinical Trials
Step 6b: Robustness analyses of the saved test-set predictions.

Answers four questions the main table cannot:
  1. Are the differences between models real?  -> paired bootstrap 95% CIs
  2. Does performance hold up year by year?    -> metrics per start year 2016-2019
  3. Can the scores be read as probabilities?  -> calibration curves + Brier score
  4. Where does the model work better/worse?   -> metrics per phase and sponsor class

Reads data/predictions/<model>.npz (main setting, no enrollment) (from classical_models.py and dnn.py),
data/processed/data.npz (trial ids, same row order as the predictions) and
data/cohort.csv (start year, phase, sponsor class). No model is retrained.

Outputs
  results/tables/bootstrap_ci.csv / .md
  results/tables/by_year.csv / .md        results/figures/by_year.png
  results/tables/calibration.csv / .md    results/figures/calibration.png
  results/tables/subgroups.csv / .md

Usage (from the repo root, after classical_models.py and dnn.py)
  python src/analysis.py
  python src/analysis.py --n-boot 200   # faster, wider-grained CIs
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import COLORS, INK, MODELS, MUTED, NAMES, STYLES, plt  # noqa: E402  (shared style)
from metrics import recall_at_top  # noqa: E402

SEED = 42
# Models whose scores are probabilities. SVM scores are distances to the
# boundary, so a calibration curve is meaningless for them.
PROB_MODELS = ["logreg", "rf", "hgb", "dnn"]
MIN_GROUP_N, MIN_GROUP_POS = 200, 20   # skip subgroups too small for a stable PR-AUC


def ranking_metrics(y, s):
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "recall_at_top20": recall_at_top(y, s, 0.20)}


def md_table(df, index_name, fmt="{:.3f}"):
    cols = list(df.columns)
    lines = [f"| {index_name} | " + " | ".join(map(str, cols)) + " |",
             "|---|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append(f"| {idx} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load():
    preds = {}
    for m in MODELS:
        f = f"data/predictions/{m}.npz"
        if os.path.exists(f):
            d = np.load(f)
            preds[m] = d["scores"].astype(np.float64)
            y = d["y_test"]
    if not preds:
        raise SystemExit("No predictions found. Run classical_models.py and dnn.py first.")

    ids = np.load("data/processed/data.npz", allow_pickle=True)["ids_test"]
    cohort = pd.read_csv("data/cohort.csv",
                         usecols=["nct_id", "start_year", "phase", "lead_sponsor_class"])
    meta = cohort.set_index("nct_id").loc[ids].reset_index()
    meta["phase"] = meta["phase"].fillna("MISSING").str.upper()
    meta["lead_sponsor_class"] = meta["lead_sponsor_class"].fillna("MISSING").str.upper()
    assert len(meta) == len(y)
    return preds, y, meta


# ------------------------------------------------------------- 1. bootstrap
def bootstrap(preds, y, n_boot, out):
    rng = np.random.default_rng(SEED)
    models = list(preds)
    point = {m: ranking_metrics(y, preds[m]) for m in models}
    best = max(models, key=lambda m: point[m]["pr_auc"])
    draws = {m: [] for m in models}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))   # same resample for every model (paired)
        for m in models:
            draws[m].append(ranking_metrics(y[idx], preds[m][idx]))

    rows = []
    for m in models:
        d = pd.DataFrame(draws[m])
        row = {"model": NAMES[m]}
        for k in ["pr_auc", "roc_auc", "recall_at_top20"]:
            lo, hi = np.percentile(d[k], [2.5, 97.5])
            row.update({k: point[m][k], f"{k}_lo": lo, f"{k}_hi": hi})
        diff = pd.DataFrame(draws[best])["pr_auc"] - d["pr_auc"]
        row["pr_auc_gap_to_best"] = point[best]["pr_auc"] - point[m]["pr_auc"]
        row["gap_lo"], row["gap_hi"] = np.percentile(diff, [2.5, 97.5])
        row["gap_significant"] = m != best and row["gap_lo"] > 0
        rows.append(row)
    ci = pd.DataFrame(rows)
    ci.round(4).to_csv(f"{out}/bootstrap_ci.csv", index=False)

    show = pd.DataFrame({
        "PR-AUC [95% CI]": [f"{r.pr_auc:.3f} [{r.pr_auc_lo:.3f}, {r.pr_auc_hi:.3f}]" for r in ci.itertuples()],
        "ROC-AUC [95% CI]": [f"{r.roc_auc:.3f} [{r.roc_auc_lo:.3f}, {r.roc_auc_hi:.3f}]" for r in ci.itertuples()],
        "Recall@top20% [95% CI]": [f"{r.recall_at_top20:.3f} [{r.recall_at_top20_lo:.3f}, {r.recall_at_top20_hi:.3f}]"
                                   for r in ci.itertuples()],
        f"PR-AUC gap to {NAMES[best]} [95% CI]": [
            "(best)" if m == best else
            f"{r.pr_auc_gap_to_best:.3f} [{r.gap_lo:.3f}, {r.gap_hi:.3f}]{' *' if r.gap_significant else ''}"
            for m, r in zip(models, ci.itertuples())],
    }, index=ci["model"])
    with open(f"{out}/bootstrap_ci.md", "w") as f:
        f.write(md_table(show, "Model"))
        f.write(f"\n{n_boot} paired bootstrap resamples of the {len(y):,} test trials. "
                f"* = the gap's 95% CI excludes 0 (the best model is really better).\n")
    return ci, best


# ------------------------------------------------------------- 2. by year
def by_year(preds, y, meta, out, fig_path):
    rows = []
    for year, g in meta.groupby("start_year"):
        idx = g.index.to_numpy()
        for m, s in preds.items():
            rows.append({"year": int(year), "model": m, "n": len(idx),
                         "terminated_rate": y[idx].mean(), **ranking_metrics(y[idx], s[idx])})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(f"{out}/by_year.csv", index=False)
    wide = df.pivot(index="year", columns="model", values="pr_auc")[list(preds)]
    wide.columns = [f"PR-AUC {NAMES[m]}" for m in wide.columns]
    info = df.groupby("year")[["n", "terminated_rate"]].first()
    table = pd.concat([info.assign(n=info["n"].map("{:,}".format)), wide], axis=1)
    table = table.rename(columns={"n": "Trials", "terminated_rate": "Terminated (random PR-AUC)"})
    with open(f"{out}/by_year.md", "w") as f:
        f.write(md_table(table, "Start year"))

    years = sorted(df["year"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC by start year"),
                              (axes[1], "roc_auc", "ROC-AUC by start year")]:
        for m in preds:
            d = df[df["model"] == m].sort_values("year")
            ax.plot(d["year"], d[metric], color=COLORS[m], linestyle=STYLES[m], linewidth=2,
                    marker="o", markersize=8, label=NAMES[m])
        base = info["terminated_rate"] if metric == "pr_auc" else pd.Series(0.5, index=years)
        ax.plot(years, base.loc[years], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
        ax.text(years[0], base.loc[years[0]] + 0.005, "random", color=MUTED, fontsize=9,
                va="bottom")
        ax.set_xticks(years)
        ax.set_title(title)
        ax.set_xlabel("Trial start year (test set)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0.45, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    return df


# ------------------------------------------------------------- 3. calibration
def calibration(preds, y, out, fig_path, n_bins=10):
    rows = []
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.text(0.55, 0.6, "perfectly calibrated", color=MUTED, rotation=41, fontsize=9)
    for m in [m for m in PROB_MODELS if m in preds]:
        p = np.clip(preds[m], 0, 1)
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, color=COLORS[m], linestyle=STYLES[m], linewidth=2,
                marker="o", markersize=8, label=NAMES[m])
        rows.append({"model": NAMES[m], "brier": brier_score_loss(y, p),
                     "mean_predicted": p.mean(), "observed_rate": y.mean()})
    base = y.mean()
    rows.append({"model": "Constant base rate (reference)", "brier": base * (1 - base),
                 "mean_predicted": base, "observed_rate": base})
    cal = pd.DataFrame(rows).set_index("model")
    cal.round(4).to_csv(f"{out}/calibration.csv")
    with open(f"{out}/calibration.md", "w") as f:
        f.write(md_table(cal.rename(columns={"brier": "Brier score (lower = better)",
                                             "mean_predicted": "Mean predicted probability",
                                             "observed_rate": "Observed termination rate"}),
                         "Model", fmt="{:.4f}"))
        f.write("\nSVMs are left out: their scores are distances to the boundary, not "
                "probabilities.\n")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability (decile bins)",
           ylabel="Observed fraction terminated", title="Calibration (test set, 2016–2019)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path)
    plt.close(fig)
    return cal


# ------------------------------------------------------------- 4. subgroups
def subgroups(preds, y, meta, out):
    rows = []
    for col, label in [("phase", "Phase"), ("lead_sponsor_class", "Lead sponsor")]:
        for value, g in meta.groupby(col):
            idx = g.index.to_numpy()
            n_pos = int(y[idx].sum())
            if len(idx) < MIN_GROUP_N or n_pos < MIN_GROUP_POS:
                continue
            for m, s in preds.items():
                rows.append({"variable": label, "group": value, "model": m, "n": len(idx),
                             "terminated_rate": y[idx].mean(),
                             "pr_auc": average_precision_score(y[idx], s[idx]),
                             "roc_auc": roc_auc_score(y[idx], s[idx])})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(f"{out}/subgroups.csv", index=False)
    with open(f"{out}/subgroups.md", "w") as f:
        for label, d in df.groupby("variable", sort=False):
            wide = d.pivot(index="group", columns="model", values="pr_auc")[list(preds)]
            wide.columns = [NAMES[m] for m in wide.columns]
            info = d.groupby("group")[["n", "terminated_rate"]].first()
            t = pd.concat([info.assign(n=info["n"].map("{:,}".format)), wide], axis=1)
            t = t.sort_values("terminated_rate", ascending=False).rename(
                columns={"n": "Trials", "terminated_rate": "Terminated (random PR-AUC)"})
            f.write(f"### Test PR-AUC by {label.lower()}\n\n{md_table(t, label)}\n")
        f.write(f"Groups with fewer than {MIN_GROUP_N} trials or {MIN_GROUP_POS} terminations "
                "are left out. Compare each PR-AUC with that group's own random baseline.\n")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    tdir, fdir = "results/tables", "results/figures"
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)

    preds, y, meta = load()
    print(f"{len(preds)} models, {len(y):,} test trials")

    print(f"Bootstrap ({args.n_boot} resamples)...")
    ci, best = bootstrap(preds, y, args.n_boot, tdir)
    print("By start year...")
    by_year(preds, y, meta, tdir, f"{fdir}/by_year.png")
    print("Calibration...")
    cal = calibration(preds, y, tdir, f"{fdir}/calibration.png")
    print("Subgroups...")
    subgroups(preds, y, meta, tdir)

    print(f"\n================ BOOTSTRAP 95% CIs (best = {NAMES[best]}) ================")
    print(ci[["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "pr_auc_gap_to_best",
              "gap_lo", "gap_hi", "gap_significant"]].round(3).to_string(index=False))
    print("\n================ CALIBRATION ================")
    print(cal.round(4).to_string())
    print(f"\nSaved tables to {tdir}/ and figures to {fdir}/")


if __name__ == "__main__":
    main()
