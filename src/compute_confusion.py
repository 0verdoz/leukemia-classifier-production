"""Confusion matrices for every Rahi model on unseen (held-out) data.

Two kinds of unseen-data test, both with TP/FP/TN/FN counted out of n:
1. Held-out pooled: the same stratified 80/20 splits as v2/v3 (seeds
   42, 7, 123, 2024, 99), predictions pooled across the 5 test sets
   (n = 260: 230 ALL + 30 Normal). Classical models are REFIT with the
   exact v2/v3 recipes (same code, copied verbatim). Deep-learning models
   are NOT refit: their confusion matrices are reconstructed from the
   recorded per-seed recalls in rahi_v2_metrics.json and
   rahi_v3_metrics.json, and the reconstruction is verified exactly -
   every seed's accuracy and precision must match the recorded values
   to 4 decimals, or the config is reported as missing, not guessed.
2. LOGO: leave one GEO study out, train on the other 7, test on the
   held-out study. GSE13159 cannot be held out (all 30 Normal samples
   live there, so the training fold would have no Normal class). Every
   other held-out study is ALL-only, so its matrix is TP = n, FN = 0,
   FP = TN = 0 when every sample is caught - the number that matters
   is how many of the unseen-study ALL samples were caught.

Positive class: ALL (1). TP = ALL called ALL. FP = Normal called ALL.
TN = Normal called Normal. FN = ALL missed (called Normal).
Threshold 0.5 for every model, as in v2/v3.
Writes results/confusion_matrices.json. Refits from the raw CSV only;
never loads a .pkl.
"""

import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import (AdaBoostClassifier,
                               HistGradientBoostingClassifier,
                               RandomForestClassifier, StackingClassifier,
                               VotingClassifier)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEEDS = [42, 7, 123, 2024, 99]
DATA = os.path.join(os.path.dirname(__file__), "..", "data", "rahi")
RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

expr = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
                   index_col=0)
meta = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))
meta = meta.set_index("sample_id").loc[expr.columns]
X = expr.T.values.astype(float)
y = (meta["subtype"].values != "Normal").astype(int)   # 1 = ALL, 0 = Normal
geo = meta["dataset_id"].values
print(f"data: {X.shape[0]} samples x {X.shape[1]} genes | "
      f"ALL {int(y.sum())} / Normal {int((y == 0).sum())}", flush=True)


def preprocess(X_train, y_train, X_test):
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X_train, y_train)
    return pipe.transform(X_train), pipe.transform(X_test)


def maybe_smote(X_train, y_train, use_smote, seed):
    if use_smote:
        return SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_train, y_train)
    return X_train, y_train


# ------------------------------------------------------------- classical
# Fit code copied verbatim from train_rahi_v3.py (RF/GB/LR identical to v2).
def make_rf(seed, balanced):
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample" if balanced else None,
        random_state=seed, n_jobs=-1)


def make_gb(seed, balanced):
    return HistGradientBoostingClassifier(
        class_weight="balanced" if balanced else None, random_state=seed)


def make_lr(seed, balanced):
    return LogisticRegression(
        class_weight="balanced" if balanced else None,
        max_iter=2000, random_state=seed)


def fit_classical(kind, X_train, y_train, use_smote, seed):
    X_tr, y_tr = maybe_smote(X_train, y_train, use_smote, seed)
    balanced = not use_smote  # when not SMOTE-ing, use class weights
    if kind == "gaussian_nb":
        m = GaussianNB()
    elif kind == "adaboost":
        m = AdaBoostClassifier(n_estimators=200, random_state=seed)
    elif kind == "xgboost":
        spw = None if use_smote else int((y_train == 1).sum()) / int((y_train == 0).sum())
        m = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8,
                          scale_pos_weight=spw, eval_metric="logloss",
                          random_state=seed, n_jobs=-1)
    elif kind == "lightgbm":
        m = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           num_leaves=15, min_child_samples=10,
                           class_weight="balanced" if balanced else None,
                           random_state=seed, verbose=-1)
    elif kind == "voting":
        m = VotingClassifier(
            estimators=[("rf", make_rf(seed, balanced)),
                        ("gb", make_gb(seed, balanced)),
                        ("lr", make_lr(seed, balanced))],
            voting="soft")
    elif kind == "stacking":
        m = StackingClassifier(
            estimators=[("rf", make_rf(seed, balanced)),
                        ("gb", make_gb(seed, balanced)),
                        ("lr", make_lr(seed, balanced))],
            final_estimator=LogisticRegression(max_iter=2000,
                                               random_state=seed),
            cv=3, stack_method="predict_proba", passthrough=False)
    elif kind in ("random_forest", "gradient_boosting", "logistic_regression"):
        m = {"random_forest": make_rf, "gradient_boosting": make_gb,
             "logistic_regression": make_lr}[kind](seed, balanced)
    else:
        raise ValueError(kind)
    m.fit(X_tr, y_tr)
    return m


# ------------------------------------------------------------- confusion matrix helpers
def cm_from_labels(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    n = tp + fp + tn + fn
    assert n == len(y_true), "count mismatch"
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": n,
            "correct": tp + tn,
            "accuracy": round((tp + tn) / n, 4) if n else None}


def pool(cms):
    tp = sum(c["TP"] for c in cms)
    fp = sum(c["FP"] for c in cms)
    tn = sum(c["TN"] for c in cms)
    fn = sum(c["FN"] for c in cms)
    n = tp + fp + tn + fn
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "n": n,
            "correct": tp + tn,
            "accuracy": round((tp + tn) / n, 4) if n else None}


def derive_cm(rows, n_pos, n_neg):
    """Rebuild per-seed confusion matrices from recorded per-seed metrics.

    recall_ALL = TP / n_pos, recall_Normal = TN / n_neg, accuracy =
    (TP + TN) / (n_pos + n_neg), precision_ALL = TP / (TP + FP). All
    recorded to 4 decimals, so TP and TN are recovered exactly and the
    rebuild is checked three ways per seed. Raises if any check fails.
    """
    cms = []
    for r in rows:
        tp = int(round(r["recall_ALL"] * n_pos))
        tn = int(round(r["recall_Normal"] * n_neg))
        fn = n_pos - tp
        fp = n_neg - tn
        assert abs(r["recall_ALL"] - tp / n_pos) < 0.00006, f"recall_ALL mismatch {r}"
        assert abs(r["recall_Normal"] - tn / n_neg) < 0.00006, f"recall_Normal mismatch {r}"
        assert round((tp + tn) / (n_pos + n_neg), 4) == r["accuracy"], \
            f"accuracy mismatch {r}"
        if tp + fp > 0:
            assert round(tp / (tp + fp), 4) == r["precision_ALL"], \
                f"precision mismatch {r}"
        else:
            assert r["precision_ALL"] == 0.0, f"precision mismatch {r}"
        cms.append(cm_from_labels(
            np.array([1] * n_pos + [0] * n_neg),
            np.array([1] * tp + [0] * fn + [0] * tn + [1] * fp)))
    return cms


# ------------------------------------------------------------- 1. held-out pooled
splits = []
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)
    splits.append((seed, X_tr_p, X_te_p, y_tr, y_te))
    print(f"seed {seed}: train {X_tr_p.shape} test {X_te_p.shape} "
          f"(test ALL {int((y_te == 1).sum())}, Normal {int((y_te == 0).sum())})",
          flush=True)

v2 = json.load(open(os.path.join(RESULTS, "rahi_v2_metrics.json")))["per_seed"]
v3 = json.load(open(os.path.join(RESULTS, "rahi_v3_metrics.json")))["per_seed"]
recorded = {**v2, **v3}

CLASSICAL = ["random_forest", "gradient_boosting", "logistic_regression",
             "gaussian_nb", "adaboost", "xgboost", "lightgbm",
             "voting", "stacking"]
DL = {"fnn": v2, "rnn": v2, "cnn1d": v3, "lstm": v3, "gru": v3,
      "transformer": v3}

held_out = {}
for kind in CLASSICAL:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__no_smote"
        per_seed = []
        for seed, X_tr_p, X_te_p, y_tr, y_te in splits:
            m = fit_classical(kind, X_tr_p, y_tr, use_smote, seed)
            proba = m.predict_proba(X_te_p)[:, 1]
            per_seed.append(cm_from_labels(y_te, (proba >= 0.5).astype(int)))
        # Cross-check the refit against the recorded per-seed metrics.
        try:
            derived = derive_cm(recorded[key], 46, 6)
            match = all(a == b for a, b in zip(per_seed, derived))
        except AssertionError as exc:
            print(f"WARNING {key}: derivation check failed: {exc}", flush=True)
            match = False
        held_out[key] = {
            "method": "refit (exact v2/v3 recipe)",
            "refit_matches_recorded": match,
            "per_seed": per_seed,
            "pooled": pool(per_seed),
        }
        p = held_out[key]["pooled"]
        print(f"{key}: pooled {p['correct']} correct out of {p['n']} "
              f"(acc {p['accuracy']}) TP {p['TP']} FP {p['FP']} "
              f"TN {p['TN']} FN {p['FN']} | refit matches recorded: {match}",
              flush=True)

for kind, src in DL.items():
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__class_weight"
        try:
            per_seed = derive_cm(src[key], 46, 6)
            held_out[key] = {
                "method": "derived from recorded per-seed metrics (exact, verified)",
                "per_seed": per_seed,
                "pooled": pool(per_seed),
            }
            p = held_out[key]["pooled"]
            print(f"{key}: pooled {p['correct']} correct out of {p['n']} "
                  f"(acc {p['accuracy']}) TP {p['TP']} FP {p['FP']} "
                  f"TN {p['TN']} FN {p['FN']} (derived, verified)", flush=True)
        except AssertionError as exc:
            print(f"WARNING {key}: derivation FAILED, numbers NOT reported: {exc}",
                  flush=True)
            held_out[key] = {"method": "derivation failed - not reported",
                             "error": str(exc)}

# ------------------------------------------------------------- 2. LOGO
LOGO_MODELS = ["adaboost", "gradient_boosting", "random_forest", "xgboost",
               "lightgbm", "logistic_regression", "gaussian_nb"]
LOGO_SEED = 42
studies = sorted(set(geo))
logo = {"note": ("GSE13159 cannot be held out: all 30 Normal samples live "
                 "there, so a training fold without it has no Normal class. "
                 "Every other held-out study is ALL-only, so its matrix is "
                 "TP = n, FN = 0, FP = TN = 0 when every sample is caught."),
        "seed": LOGO_SEED,
        "held_out_studies": [g for g in studies if g != "GSE13159"],
        "per_config": {}}
for kind in LOGO_MODELS:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__no_smote"
        per_study = {}
        for g in studies:
            te = geo == g
            tr = ~te
            if len(np.unique(y[tr])) < 2:
                per_study[g] = {"skipped": "cannot train: no Normal samples "
                                "in the training fold"}
                continue
            X_tr_p, X_te_p = preprocess(X[tr], y[tr], X[te])
            m = fit_classical(kind, X_tr_p, y[tr], use_smote, LOGO_SEED)
            proba = m.predict_proba(X_te_p)[:, 1]
            per_study[g] = cm_from_labels(y[te], (proba >= 0.5).astype(int))
        done = [c for c in per_study.values() if "TP" in c]
        logo["per_config"][key] = {
            "per_study": per_study,
            "pooled": pool(done),
        }
        p = logo["per_config"][key]["pooled"]
        print(f"LOGO {key}: pooled {p['correct']} correct out of {p['n']} "
              f"(acc {p['accuracy']}) TP {p['TP']} FN {p['FN']}", flush=True)

out = {
    "positive_class": "ALL (1 = ALL, 0 = Normal)",
    "threshold": 0.5,
    "seeds": SEEDS,
    "test_size_per_seed": {"n": 52, "n_ALL": 46, "n_Normal": 6},
    "held_out_pooled": held_out,
    "logo": logo,
}
with open(os.path.join(RESULTS, "confusion_matrices.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nresults written to results/confusion_matrices.json")
