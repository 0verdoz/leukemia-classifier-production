"""Rahi ALL vs Normal classifier - v1.

Task: predict whether a sample is leukaemia (ALL) or a healthy control (Normal)
from gene expression. Data: Rahi 2025 balanced set (Zenodo 17008431),
258 samples x 54,675 genes, RMA-normalized microarray.

Rules this script follows (the Abbasi paper broke all of them):
- The test set is held out FIRST and never touched by feature selection.
- Feature selection runs on the training fold only (inside a Pipeline).
- No scaling of the target; the target is never part of any transform.
- Accuracy is reported, but precision / recall / F1 / ROC-AUC are the real
  metrics: the data is 228 ALL vs 30 Normal (88% / 12%), so a model that
  always says "ALL" scores 88% accuracy and is useless.
- Every random step is seeded (42) so the run is reproducible.

Outputs (results/):
- rahi_v1_metrics.json - test + cross-validated metrics for every model
- rahi_v1_model.pkl - the best fitted pipeline (scaler + selector + model),
  for the front-end / ETL later
- rahi_v1_selected_genes.txt - the genes the winning pipeline uses
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "rahi")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# ---------------------------------------------------------------- load + label
expr = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
                   index_col=0)                       # genes x samples
meta = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))

print(f"expression matrix: {expr.shape[0]} genes x {expr.shape[1]} samples")
print(f"value range: min={np.nanmin(expr.values):.4f} max={np.nanmax(expr.values):.4f} "
      f"mean={np.nanmean(expr.values):.4f}")
print(f"missing values in expression: {int(np.isnan(expr.values).sum())}")

# Samples are columns in the expression file; metadata rows are samples.
meta = meta.set_index("sample_id").loc[expr.columns]
assert (meta.index == expr.columns).all()
X = expr.T.values.astype(float)                        # samples x genes
gene_names = np.array(expr.index)
y = (meta["subtype"].values != "Normal").astype(int)   # 1 = ALL, 0 = Normal
print(f"samples: {len(y)} | ALL: {int(y.sum())} | Normal: {int((y == 0).sum())}")

# ---------------------------------------------------------------- split first
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)
print(f"train: {X_train.shape} (ALL {int(y_train.sum())}, "
      f"Normal {int((y_train == 0).sum())}) | "
      f"test: {X_test.shape} (ALL {int(y_test.sum())}, "
      f"Normal {int((y_test == 0).sum())})")

# ---------------------------------------------------------------- models
# Feature selection: drop near-constant genes, then top 200 by ANOVA F on
# the training data only. Everything lives in a Pipeline so cross-validation
# cannot leak the test fold into selection either.
def make_pipeline(model):
    return Pipeline([
        # 5,400 missing values in the matrix (0.04%) - median-impute, fit on
        # training data only, before anything else touches the features.
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
        ("model", model),
    ])

models = {
    "logistic_regression": make_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=2000,
                           random_state=SEED)),
    "random_forest": make_pipeline(
        RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)),
    "gradient_boosting": make_pipeline(
        HistGradientBoostingClassifier(class_weight="balanced",
                                       random_state=SEED)),
    "mlp": make_pipeline(
        MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.1, max_iter=1000,
                      random_state=SEED)),
}

# ---------------------------------------------------------------- evaluate
def report(name, y_true, y_pred, y_score):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_ALL": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_ALL": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_ALL": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision_Normal": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_Normal": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),  # [[TN, FP], [FN, TP]]
    }

results = {}
best_name, best_auc = None, -1.0
for name, pipe in models.items():
    # 5-fold CV on the TRAINING set only (selection inside the pipeline).
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_pred = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_auc = roc_auc_score(y_train, cv_pred)
    # Fit on the full training set, evaluate once on the held-out test set.
    pipe.fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= 0.5).astype(int)
    results[name] = {
        "cv_roc_auc_train": round(float(cv_auc), 4),
        "test": report(name, y_test, test_pred, test_proba),
    }
    print(f"\n{name}: CV ROC-AUC (train) = {cv_auc:.4f} | "
          f"test ROC-AUC = {results[name]['test']['roc_auc']:.4f} | "
          f"test acc = {results[name]['test']['accuracy']:.4f} | "
          f"recall ALL = {results[name]['test']['recall_ALL']:.4f} | "
          f"recall Normal = {results[name]['test']['recall_Normal']:.4f}")
    print("confusion [[TN, FP], [FN, TP]]:",
          results[name]["test"]["confusion_matrix"])
    if results[name]["test"]["roc_auc"] > best_auc:
        best_auc, best_name = results[name]["test"]["roc_auc"], name

# ---------------------------------------------------------------- save best
best_pipe = models[best_name]
joblib.dump(best_pipe, os.path.join(RESULTS, "rahi_v1_model.pkl"))
selector = best_pipe.named_steps["sel"]
selected = gene_names[best_pipe.named_steps["var"].get_support()][
    selector.get_support()]
with open(os.path.join(RESULTS, "rahi_v1_selected_genes.txt"), "w") as f:
    f.write("\n".join(selected))
with open(os.path.join(RESULTS, "rahi_v1_metrics.json"), "w") as f:
    json.dump({"best_model": best_name, "models": results}, f, indent=2)

print(f"\nbest model on held-out test (ROC-AUC): {best_name} ({best_auc:.4f})")
print(f"selected genes saved: {len(selected)}")
print("results written to results/rahi_v1_metrics.json")
