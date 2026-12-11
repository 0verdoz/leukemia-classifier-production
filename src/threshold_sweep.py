"""Dedicated AdaBoost threshold sweep on held-out Rahi data.

Day 1 of the finish-two-projects-this-week plan (Fri 11 Dec 2026).

Rebuilds the v3 protocol EXACTLY (same 5 seeds, same stratified 80/20
splits, same preprocessing fit on train only, SMOTE on train only,
AdaBoost n_estimators=200) and sweeps the decision threshold from 0.30
to 0.70 in 0.05 steps, scoring each threshold per seed. This is the
sweep the v3 run never did for AdaBoost: the threshold sweep in
results/rahi_deepdive.json belongs to a DIFFERENT model and must not
be quoted for AdaBoost.

Outputs: results/rahi_v3_threshold_sweep.json (per-threshold mean/std
across seeds, pooled confusion over all 5 held-out sets, per-seed rows)
plus a printed table.

Decision rule, stated before looking at the numbers: missing an ALL
case is worse than missing a Normal one, so among thresholds whose
mean ALL recall stays >= 0.98, pick the one with the highest mean
Normal recall; report also the accuracy-max and balanced-accuracy-max
thresholds so the trade-off is visible.

Run:  venv/bin/python src/threshold_sweep.py   (from the repo root)
"""

import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(REPO, "data", "rahi")
RESULTS = os.path.join(REPO, "results")

SEEDS = [42, 7, 123, 2024, 99]  # v3's actual seeds
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30..0.70


def preprocess(X_train, y_train, X_test):
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X_train, y_train)
    return pipe.transform(X_train), pipe.transform(X_test)


def main():
    expr = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
                       index_col=0)
    meta = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))
    meta = meta.set_index("sample_id").loc[expr.columns]
    X = expr.T.values.astype(float)
    y = (meta["subtype"].values != "Normal").astype(int)  # 1 = ALL, 0 = Normal
    print(f"data: {X.shape[0]} samples x {X.shape[1]} genes", flush=True)

    # One held-out probability vector per seed, v3 protocol.
    seed_probas = []
    for seed in SEEDS:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=y)
        X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)
        X_res, y_res = SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_tr_p, y_tr)
        m = AdaBoostClassifier(n_estimators=200, random_state=seed)
        m.fit(X_res, y_res)
        proba = m.predict_proba(X_te_p)[:, 1]
        seed_probas.append((seed, y_te, proba))
        print(f"seed {seed}: held-out n={len(y_te)}, "
              f"AUC check at 0.5 acc="
              f"{accuracy_score(y_te, (proba >= 0.5).astype(int)):.4f}",
              flush=True)

    rows = {}
    for t in THRESHOLDS:
        per_seed = []
        tp = fp = tn = fn = 0
        for seed, y_te, proba in seed_probas:
            pred = (proba >= t).astype(int)
            per_seed.append({
                "seed": seed,
                "accuracy": round(float(accuracy_score(y_te, pred)), 4),
                "recall_ALL": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                "recall_Normal": round(float(recall_score(y_te, pred, pos_label=0, zero_division=0)), 4),
                "precision_ALL": round(float(precision_score(y_te, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
            })
            c = confusion_matrix(y_te, pred, labels=[0, 1])
            tn += int(c[0, 0]); fp += int(c[0, 1])
            fn += int(c[1, 0]); tp += int(c[1, 1])
        keys = ["accuracy", "recall_ALL", "recall_Normal", "precision_ALL", "f1"]
        summary = {}
        for k in keys:
            vals = [r[k] for r in per_seed]
            summary[k] = {"mean": round(float(np.mean(vals)), 4),
                          "std": round(float(np.std(vals)), 4)}
        # Balanced accuracy = mean of the two recalls.
        summary["balanced_accuracy"] = {
            "mean": round((summary["recall_ALL"]["mean"]
                           + summary["recall_Normal"]["mean"]) / 2, 4),
            "std": round(float(np.std([
                (r["recall_ALL"] + r["recall_Normal"]) / 2
                for r in per_seed])), 4)}
        rows[str(t)] = {
            "per_seed": per_seed,
            "mean": summary,
            "pooled_confusion_n260": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        }

    out = {
        "model": "AdaBoost + SMOTE, v3 protocol",
        "seeds": SEEDS,
        "thresholds": THRESHOLDS,
        "note": ("Held-out only. The sweep in results/rahi_deepdive.json "
                 "is for a different model and was NOT used."),
        "thresholds": rows,
    }
    out_path = os.path.join(RESULTS, "rahi_v3_threshold_sweep.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}\n")

    print(f"{'thr':>5} {'acc':>7} {'recALL':>7} {'recNorm':>7} "
          f"{'prec':>7} {'balAcc':>7}  pooled TP/FP/TN/FN")
    for t in THRESHOLDS:
        s = rows[str(t)]["mean"]
        c = rows[str(t)]["pooled_confusion_n260"]
        print(f"{t:>5.2f} {s['accuracy']['mean']:>7.4f} "
              f"{s['recall_ALL']['mean']:>7.4f} "
              f"{s['recall_Normal']['mean']:>7.4f} "
              f"{s['precision_ALL']['mean']:>7.4f} "
              f"{s['balanced_accuracy']['mean']:>7.4f}  "
              f"{c['TP']}/{c['FP']}/{c['TN']}/{c['FN']}")

    def best(key):
        return max(THRESHOLDS,
                   key=lambda t: rows[str(t)]["mean"][key]["mean"])

    print(f"\nbest by mean accuracy:            {best('accuracy'):.2f}")
    print(f"best by mean balanced accuracy:   {best('balanced_accuracy'):.2f}")
    safe = [t for t in THRESHOLDS
            if rows[str(t)]["mean"]["recall_ALL"]["mean"] >= 0.98]
    if safe:
        best_safe = max(safe, key=lambda t: rows[str(t)]["mean"]["recall_Normal"]["mean"])
        print(f"best Normal recall with mean ALL recall >= 0.98: "
              f"{best_safe:.2f} "
              f"(mean Normal recall "
              f"{rows[str(best_safe)]['mean']['recall_Normal']['mean']:.4f})")
    print(f"0.5 row: mean acc "
          f"{rows['0.5']['mean']['accuracy']['mean']:.4f}, ALL recall "
          f"{rows['0.5']['mean']['recall_ALL']['mean']:.4f}, Normal recall "
          f"{rows['0.5']['mean']['recall_Normal']['mean']:.4f}")


if __name__ == "__main__":
    main()
