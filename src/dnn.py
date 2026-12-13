"""
CS 6140 Project - Predicting Early Termination of Clinical Trials
Step 4: Deep neural network (feed-forward MLP) in PyTorch.

Architecture
  [Linear -> BatchNorm -> ReLU -> Dropout] x depth  ->  Linear (1 logit)
  Loss: BCEWithLogitsLoss, optionally class-weighted (pos_weight = #completed / #terminated)
  Optimizer: Adam. Early stopping on validation PR-AUC.

Hyperparameter search (stratified 5-fold CV on the TRAIN years, scored by PR-AUC)
  A sequential one-at-a-time search: hyperparameters are tuned in the order below,
  each time keeping the best value found so far. This shows the effect of each
  hyperparameter on its own and needs far fewer runs than a full grid.
      hidden layers  ->  learning rate  ->  dropout  ->  batch size  ->  class weighting
  Inside every fold, 10% of the fold's training part is held out for early stopping,
  so the scoring fold is never used for training decisions.

Final model
  Retrained on all training years (again with a 10% early-stopping split), decision
  threshold chosen from the best setting's out-of-fold CV scores (max F1), and
  evaluated once on the 2016-2019 test set.

Outputs
  results/cv_dnn<tag>.csv               every setting tried, with CV PR-AUC / ROC-AUC
  results/test_metrics_dnn<tag>.csv     test metrics of the final model
  results/dnn_learning_curve<tag>.png   loss and validation PR-AUC per epoch
  data/predictions/dnn<tag>.npz         test-set scores (for evaluate.py)
  data/models/dnn<tag>.pt               trained weights + config

Usage (from the repo root)
  python src/dnn.py --quick        # fast smoke test (~1-2 min)
  python src/dnn.py                # full search
  python src/dnn.py --data data/processed_with_enrollment --tag _with_enrollment
"""

import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import best_f1_threshold, compute_metrics  # noqa: E402

SEED = 42

BASE_CONFIG = {
    "hidden": [128, 64],
    "lr": 1e-3,
    "dropout": 0.2,
    "batch_size": 512,
    "class_weight": "balanced",
}
SEARCH_SPACE = [  # tuned in this order
    ("hidden", [[64], [128, 64], [256, 128, 64], [256, 256, 256]]),
    ("lr", [1e-4, 1e-3, 1e-2]),
    ("dropout", [0.0, 0.2, 0.5]),
    ("batch_size", [128, 512, 2048]),
    ("class_weight", [None, "balanced"]),
]
MAX_EPOCHS = 40
PATIENCE = 5


# ---------------------------------------------------------------- model
class MLP(nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, X, device, batch=8192):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i:i + batch], device=device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out)


def train_one(X_tr, y_tr, X_es, y_es, cfg, device, max_epochs, patience, seed=SEED):
    """Train with early stopping on (X_es, y_es) PR-AUC. Returns best model + history."""
    set_seed(seed)
    model = MLP(X_tr.shape[1], cfg["hidden"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    pos_weight = None
    if cfg["class_weight"] == "balanced":
        pos_weight = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())],
                                  dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    Xt = torch.as_tensor(X_tr, device=device)
    yt = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    gen = torch.Generator().manual_seed(seed)
    best_score, best_state, best_epoch, bad = -1.0, None, 0, 0
    history = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(device)
        total = 0.0
        for i in range(0, len(Xt), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:          # BatchNorm needs at least 2 rows
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        es_scores = predict(model, X_es, device)
        es_pr = average_precision_score(y_es, es_scores)
        history.append({"epoch": epoch, "train_loss": total / len(Xt), "val_pr_auc": es_pr})

        if es_pr > best_score + 1e-4:
            best_score, best_epoch, bad = es_pr, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def cv_evaluate(X, y, cfg, folds, device, max_epochs, patience):
    """Stratified CV. Returns mean/std PR-AUC and ROC-AUC plus out-of-fold scores."""
    oof = np.zeros(len(y), dtype=np.float32)
    pr, roc, epochs = [], [], []
    for k, (tr, va) in enumerate(folds):
        X_fit, X_es, y_fit, y_es = train_test_split(
            X[tr], y[tr], test_size=0.10, stratify=y[tr], random_state=SEED + k)
        model, _, best_epoch = train_one(X_fit, y_fit, X_es, y_es, cfg, device, max_epochs, patience)
        oof[va] = predict(model, X[va], device)
        pr.append(average_precision_score(y[va], oof[va]))
        roc.append(roc_auc_score(y[va], oof[va]))
        epochs.append(best_epoch)
    return {"pr_auc": np.mean(pr), "pr_auc_std": np.std(pr),
            "roc_auc": np.mean(roc), "roc_auc_std": np.std(roc),
            "mean_best_epoch": np.mean(epochs)}, oof


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    # For a small MLP on tabular data the CPU is usually as fast as Apple's MPS.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--tag", default="")
    ap.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    ap.add_argument("--quick", action="store_true", help="20k-row subsample, tiny search")
    args = ap.parse_args()

    for d in ["results", "data/predictions", "data/models"]:
        os.makedirs(d, exist_ok=True)
    device = pick_device(args.device)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    data = np.load(os.path.join(args.data, "data.npz"), allow_pickle=True)
    X_train, y_train = data["X_train"].astype(np.float32), data["y_train"]
    X_test, y_test = data["X_test"].astype(np.float32), data["y_test"]

    search, max_epochs, patience = SEARCH_SPACE, MAX_EPOCHS, PATIENCE
    if args.quick:
        rng = np.random.default_rng(SEED)
        keep = rng.choice(len(y_train), size=min(20_000, len(y_train)), replace=False)
        X_train, y_train = X_train[keep], y_train[keep]
        search = [("hidden", [[64], [128, 64]]), ("lr", [1e-3])]
        max_epochs, patience = 3, 2

    print(f"Device {device} | train {X_train.shape} | test {X_test.shape} | "
          f"terminated {y_train.mean():.1%} train / {y_test.mean():.1%} test\n")

    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_train, y_train))
    best_cfg = dict(BASE_CONFIG)
    rows, cache = [], {}
    t0 = time.time()

    # ---- sequential one-at-a-time search --------------------------------
    for param, values in search:
        print(f"--- tuning {param} ---")
        stage = []
        for v in values:
            cfg = dict(best_cfg, **{param: v})
            key = json.dumps(cfg, sort_keys=True)
            if key not in cache:
                cache[key] = cv_evaluate(X_train, y_train, cfg, folds, device, max_epochs, patience)
            res, _ = cache[key]
            row = {"stage": param, "value": str(v), **{k: str(c) for k, c in cfg.items()}, **res}
            rows.append(row)
            stage.append((res["pr_auc"], v))
            print(f"  {param}={v!s:<18} CV PR-AUC {res['pr_auc']:.4f} ± {res['pr_auc_std']:.4f}  "
                  f"ROC-AUC {res['roc_auc']:.4f}  best epoch ~{res['mean_best_epoch']:.0f}  "
                  f"[{(time.time() - t0) / 60:.1f} min]")
        best_cfg[param] = max(stage, key=lambda t: t[0])[1]
        print(f"  -> keep {param} = {best_cfg[param]}\n")

    pd.DataFrame(rows).to_csv(f"results/cv_dnn{args.tag}.csv", index=False)
    best_res, best_oof = cache[json.dumps(best_cfg, sort_keys=True)]
    threshold = best_f1_threshold(y_train, best_oof)
    print(f"Best config: {best_cfg}")
    print(f"CV PR-AUC {best_res['pr_auc']:.4f}, ROC-AUC {best_res['roc_auc']:.4f}, "
          f"threshold {threshold:.3f}\n")

    # ---- final model on all training years -------------------------------
    X_fit, X_es, y_fit, y_es = train_test_split(
        X_train, y_train, test_size=0.10, stratify=y_train, random_state=SEED)
    model, history, best_epoch = train_one(X_fit, y_fit, X_es, y_es, best_cfg,
                                           device, max_epochs, patience)
    test_scores = predict(model, X_test, device)
    m = compute_metrics(y_test, test_scores, threshold)
    m.update({"model": "dnn", "best_params": str(best_cfg), "cv_pr_auc": best_res["pr_auc"],
              "train_rows": len(y_train), "best_epoch": best_epoch,
              "minutes": (time.time() - t0) / 60})
    cols = ["model", "pr_auc", "roc_auc", "f1", "balanced_accuracy", "precision", "recall",
            "recall_at_top20", "threshold", "cv_pr_auc", "best_params", "train_rows",
            "best_epoch", "minutes"]
    pd.DataFrame([m])[cols].to_csv(f"results/test_metrics_dnn{args.tag}.csv", index=False)

    np.savez_compressed(f"data/predictions/dnn{args.tag}.npz",
                        scores=test_scores, y_test=y_test, threshold=threshold)
    torch.save({"state_dict": model.state_dict(), "config": best_cfg,
                "n_features": X_train.shape[1]}, f"data/models/dnn{args.tag}.pt")

    # ---- learning curve of the final model -------------------------------
    h = pd.DataFrame(history)
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(h["epoch"], h["train_loss"], color="#0F7C80", label="train loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss")
    ax2 = ax1.twinx()
    ax2.plot(h["epoch"], h["val_pr_auc"], color="#E4572E", label="validation PR-AUC")
    ax2.set_ylabel("Validation PR-AUC")
    ax2.axvline(best_epoch, color="grey", linestyle="--", linewidth=1)
    fig.legend(loc="upper center", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(f"results/dnn_learning_curve{args.tag}.png", dpi=150)
    plt.close(fig)

    print("================ DNN TEST RESULTS ================")
    print(f"PR-AUC {m['pr_auc']:.3f}  ROC-AUC {m['roc_auc']:.3f}  F1 {m['f1']:.3f}  "
          f"BalAcc {m['balanced_accuracy']:.3f}  Recall@top20% {m['recall_at_top20']:.3f}")
    print(f"Total time {m['minutes']:.1f} min. Saved results/test_metrics_dnn{args.tag}.csv")


if __name__ == "__main__":
    main()