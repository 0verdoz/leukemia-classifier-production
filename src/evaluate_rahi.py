"""Rahi deep dive - test the v1 classifier completely before touching TCGA.

v1 (train_rahi.py, single 80/20 split, seed 42) said RF ROC-AUC 0.989, GB
0.975 - but the test set had only 6 Normal samples, so those numbers are
fragile. This script stress-tests them:

A. Multi-seed repeated splits - 5 different stratified 80/20 splits, RF / GB /
   LR. Mean +- std tells us whether v1 was a lucky split.
B. Repeated stratified 5-fold CV (3 repeats) - a stabler estimate than one split.
C. Leave-one-GEO-dataset-out (LOGO) - train on 7 studies, test on the 8th.
   The honest generalisation test: does the model learn leukaemia, or does it
   learn which study a sample came from? (GSE13159 alone is 120/258 samples.)
D. Per-subtype recall - out-of-fold predictions on all 258 samples, broken
   down by subtype. Which subtypes does the binary classifier miss?
E. Threshold analysis - is 0.5 the right cut-off for an 88/12 task?
F. Feature stability - do the same genes get selected across seeds, or does
   the selection change every time? Top genes by RF importance.

Outputs: results/rahi_deepdive.json + printed summary.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "rahi")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)
SEEDS = [42, 7, 123, 2024, 99]

expr = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
                   index_col=0)
meta = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))
meta = meta.set_index("sample_id").loc[expr.columns]
X = expr.T.values.astype(float)
gene_names = np.array(expr.index)
y = (meta["subtype"].values != "Normal").astype(int)   # 1 = ALL, 0 = Normal
geo = meta["dataset_id"].values
subtype = meta["subtype"].values


def make_pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


MODELS = {
    "random_forest": lambda: make_pipeline(
        RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                               random_state=42, n_jobs=-1)),
    "gradient_boosting": lambda: make_pipeline(
        HistGradientBoostingClassifier(class_weight="balanced", random_state=42)),
    "logistic_regression": lambda: make_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
}


def metrics(y_true, y_pred, y_score):
    out = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall_ALL": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "recall_Normal": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precision_ALL": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
    }
    if len(np.unique(y_true)) < 2:
        out["roc_auc"] = None   # test fold has a single class
    else:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
    return out


results = {}

# ------------------------------------------------------------------ normals per study
print("Normal samples per GEO set:")
normals = {}
for g in sorted(set(geo)):
    mask = geo == g
    normals[g] = {"n": int(mask.sum()), "normal": int((y[mask] == 0).sum()),
                  "ALL": int((y[mask] == 1).sum())}
    print(f"  {g}: {normals[g]['n']} samples, {normals[g]['normal']} Normal, "
          f"{normals[g]['ALL']} ALL")
results["normals_per_geo"] = normals

# ------------------------------------------------------------------ A. multi-seed splits
print("\n=== A. Multi-seed 80/20 splits ===")
results["multi_seed"] = {}
for name, factory in MODELS.items():
    rows = []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                             random_state=seed, stratify=y)
        pipe = factory()
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        rows.append(metrics(yte, (proba >= 0.5).astype(int), proba))
    agg = {}
    for k in ["accuracy", "roc_auc", "recall_ALL", "recall_Normal"]:
        vals = [r[k] for r in rows if r[k] is not None]
        agg[k] = {"mean": round(float(np.mean(vals)), 4),
                  "std": round(float(np.std(vals)), 4),
                  "min": round(float(np.min(vals)), 4),
                  "max": round(float(np.max(vals)), 4)}
    results["multi_seed"][name] = {"per_seed": rows, "aggregate": agg}
    print(f"  {name}: ROC-AUC {agg['roc_auc']['mean']} +- {agg['roc_auc']['std']} "
          f"(range {agg['roc_auc']['min']}-{agg['roc_auc']['max']}) | "
          f"recall Normal {agg['recall_Normal']['mean']} +- {agg['recall_Normal']['std']} | "
          f"recall ALL {agg['recall_ALL']['mean']} +- {agg['recall_ALL']['std']}")

# ------------------------------------------------------------------ B. repeated CV
print("\n=== B. Repeated 5-fold CV (3 repeats, full data) ===")
results["repeated_cv"] = {}
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
for name in ["random_forest", "gradient_boosting"]:
    aucs = []
    for tr_idx, te_idx in rskf.split(X, y):
        pipe = MODELS[name]()
        pipe.fit(X[tr_idx], y[tr_idx])
        aucs.append(roc_auc_score(y[te_idx], pipe.predict_proba(X[te_idx])[:, 1]))
    results["repeated_cv"][name] = {
        "roc_auc_mean": round(float(np.mean(aucs)), 4),
        "roc_auc_std": round(float(np.std(aucs)), 4),
        "roc_auc_min": round(float(np.min(aucs)), 4),
        "roc_auc_max": round(float(np.max(aucs)), 4)}
    print(f"  {name}: ROC-AUC {np.mean(aucs):.4f} +- {np.std(aucs):.4f} "
          f"(range {np.min(aucs):.4f}-{np.max(aucs):.4f})")

# ------------------------------------------------------------------ C. LOGO
print("\n=== C. Leave-one-GEO-dataset-out ===")
results["logo"] = {}
for name in ["random_forest", "gradient_boosting"]:
    folds = {}
    for g in sorted(set(geo)):
        te = geo == g
        tr = ~te
        if len(np.unique(y[tr])) < 2:
            folds[g] = {"n_test": int(te.sum()),
                        "n_normal_test": int((y[te] == 0).sum()),
                        "skipped": "cannot train: no Normal samples in the "
                                   "training fold (all 30 controls are in GSE13159)"}
            print(f"  {name} | hold out {g}: SKIPPED - no Normal samples left "
                  f"to train on (all 30 controls live in GSE13159)")
            continue
        pipe = MODELS[name]()
        pipe.fit(X[tr], y[tr])
        proba = pipe.predict_proba(X[te])[:, 1]
        folds[g] = {"n_test": int(te.sum()),
                    "n_normal_test": int((y[te] == 0).sum()),
                    **metrics(y[te], (proba >= 0.5).astype(int), proba)}
        print(f"  {name} | hold out {g} (n={folds[g]['n_test']}, "
              f"normal={folds[g]['n_normal_test']}): "
              f"ROC-AUC {folds[g]['roc_auc']} acc {folds[g]['accuracy']} "
              f"recall ALL {folds[g]['recall_ALL']} recall Normal {folds[g]['recall_Normal']}")
    results["logo"][name] = folds

# ------------------------------------------------------------------ D. per-subtype (out-of-fold, RF)
print("\n=== D. Per-subtype recall (RF, 5-fold out-of-fold predictions) ===")
oof_proba = cross_val_predict(MODELS["random_forest"](), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
oof_pred = (oof_proba >= 0.5).astype(int)
per_subtype = {}
for s in sorted(set(subtype)):
    mask = subtype == s
    rec = float(recall_score(y[mask], oof_pred[mask], pos_label=1 if s != "Normal" else 0, zero_division=0)) if s != "Normal" else float((oof_pred[mask] == 0).mean())
    per_subtype[s] = {"n": int(mask.sum()), "recall": round(rec, 4)}
    print(f"  {s}: n={mask.sum()}, recall={rec:.4f}")
results["per_subtype_rf_oof"] = per_subtype
print(f"  overall OOF: ROC-AUC {roc_auc_score(y, oof_proba):.4f}, "
      f"acc {accuracy_score(y, oof_pred):.4f}")

# ------------------------------------------------------------------ E. thresholds (RF OOF)
print("\n=== E. Threshold analysis (RF out-of-fold probabilities) ===")
results["thresholds"] = {}
for t in [0.3, 0.4, 0.5, 0.6, 0.7]:
    pred = (oof_proba >= t).astype(int)
    m = metrics(y, pred, oof_proba)
    m["f1_ALL"] = round(float(2 * m["precision_ALL"] * m["recall_ALL"] / (m["precision_ALL"] + m["recall_ALL"])) if (m["precision_ALL"] + m["recall_ALL"]) > 0 else 0, 4)
    results["thresholds"][str(t)] = m
    print(f"  threshold {t}: acc {m['accuracy']} recall ALL {m['recall_ALL']} "
          f"recall Normal {m['recall_Normal']} precision ALL {m['precision_ALL']} "
          f"F1 ALL {m['f1_ALL']}")

# ------------------------------------------------------------------ F. feature stability
print("\n=== F. Feature stability across seeds (RF) ===")
selected_sets = []
for seed in SEEDS:
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2,
                                      random_state=seed, stratify=y)
    pipe = MODELS["random_forest"]()
    pipe.fit(Xtr, ytr)
    sel = gene_names[pipe.named_steps["var"].get_support()][
        pipe.named_steps["sel"].get_support()]
    selected_sets.append(set(sel))
common = set.intersection(*selected_sets)
union = set.union(*selected_sets)
results["feature_stability"] = {
    "genes_in_all_5_seeds": len(common),
    "genes_in_any_seed": len(union),
    "per_seed_n": [len(s) for s in selected_sets],
}
print(f"  genes selected in all 5 seeds: {len(common)} / 200")
print(f"  genes selected in any seed: {len(union)}")

full_pipe = MODELS["random_forest"]()
full_pipe.fit(X, y)
importances = full_pipe.named_steps["model"].feature_importances_
sel_genes = gene_names[full_pipe.named_steps["var"].get_support()][
    full_pipe.named_steps["sel"].get_support()]
top_idx = np.argsort(importances)[::-1][:20]
top_genes = [{"gene": str(sel_genes[i]), "importance": round(float(importances[i]), 4)}
             for i in top_idx]
results["top_genes_rf_full_fit"] = top_genes
print("  top 20 genes by RF importance (full-data fit):")
for g in top_genes:
    print(f"    {g['gene']}: {g['importance']}")

# ------------------------------------------------------------------ G. same-study check
print("\n=== G. Same-study check: GSE13159 only (90 ALL / 30 Normal) ===")
print("All 30 controls come from GSE13159, so a model trained on the full data")
print("could be learning 'which study is this from' instead of 'is this")
print("leukaemia'. Restricting train AND test to one study removes that confound.")
results["within_gse13159"] = {}
mask13159 = geo == "GSE13159"
Xg, yg = X[mask13159], y[mask13159]
for name in ["random_forest", "gradient_boosting"]:
    rows = []
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(Xg, yg, test_size=0.2,
                                             random_state=seed, stratify=yg)
        pipe = MODELS[name]()
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        rows.append(metrics(yte, (proba >= 0.5).astype(int), proba))
    agg = {}
    for k in ["accuracy", "roc_auc", "recall_ALL", "recall_Normal"]:
        vals = [r[k] for r in rows if r[k] is not None]
        agg[k] = {"mean": round(float(np.mean(vals)), 4),
                  "std": round(float(np.std(vals)), 4)}
    results["within_gse13159"][name] = {"per_seed": rows, "aggregate": agg}
    print(f"  {name} (GSE13159 only): ROC-AUC {agg['roc_auc']['mean']} +- {agg['roc_auc']['std']} | "
          f"recall Normal {agg['recall_Normal']['mean']} +- {agg['recall_Normal']['std']} | "
          f"recall ALL {agg['recall_ALL']['mean']} +- {agg['recall_ALL']['std']}")

with open(os.path.join(RESULTS, "rahi_deepdive.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nresults written to results/rahi_deepdive.json")
