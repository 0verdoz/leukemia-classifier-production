"""Rahi v2 - FNN + RNN, SMOTE, KNN imputation.

v1's MLP scored ROC-AUC 0.51 (predicted ALL for everything). The user asked
for real neural nets (FNN + SimpleRNN, as in the Abbasi paper), SMOTE for the
88/12 imbalance, and a better missing-value fix than the median.

Changes vs v1:
- Imputation: KNNImputer(k=5) instead of median. Median fills the middle
  value and ignores all structure; KNN fills each missing value from the
  most similar samples, which fits gene-expression data better. Still inside
  the pipeline, fit on train only.
- SMOTE: applied to the TRAINING data only, after preprocessing (200 selected
  genes). Compared on/off for every model, so we can see exactly what it buys.
- Neural nets: Keras FNN (Dense 64 -> Dropout -> Dense 32 -> 1) and
  SimpleRNN (features as a 200-step sequence, 50 units, dropout 0.2 -> 1),
  Adam, binary crossentropy, early stopping. Each tried with SMOTE and with
  class weights instead.
- Preprocessing is fit ONCE per seed and shared by all models (no leakage,
  no repeated imputation): KNN impute -> variance filter -> SelectKBest(200)
  -> StandardScaler, all fit on train only.
- Evaluation: the same 5 seeds as the deep dive, stratified 80/20.

Outputs: results/rahi_v2_metrics.json + printed summary.
"""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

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


def fit_sklearn(kind, X_train, y_train, use_smote, seed):
    if use_smote:
        X_train, y_train = SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_train, y_train)
        cw = None
    else:
        cw = "balanced"
    if kind == "random_forest":
        m = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample" if cw else None,
            random_state=seed, n_jobs=-1)
    elif kind == "gradient_boosting":
        m = HistGradientBoostingClassifier(
            class_weight="balanced" if cw else None, random_state=seed)
    else:
        m = LogisticRegression(class_weight="balanced" if cw else None,
                               max_iter=2000, random_state=seed)
    m.fit(X_train, y_train)
    return m


def build_fnn(n_features, seed):
    tf.random.set_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(n_features,)),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


def build_rnn(n_features, seed):
    tf.random.set_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.SimpleRNN(50, dropout=0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


def fit_net(kind, X_train, y_train, use_smote, seed):
    if use_smote:
        X_train, y_train = SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_train, y_train)
        cw = None
    else:
        n0 = int((y_train == 0).sum())
        n1 = int((y_train == 1).sum())
        cw = {0: len(y_train) / (2 * n0), 1: len(y_train) / (2 * n1)}
    if kind == "rnn":
        X_in = X_train[:, :, np.newaxis]
        m = build_rnn(X_train.shape[1], seed)
    else:
        X_in = X_train
        m = build_fnn(X_train.shape[1], seed)
    es = EarlyStopping(monitor="val_loss", patience=10,
                       restore_best_weights=True, verbose=0)
    m.fit(X_in, y_train, validation_split=0.15, epochs=100, batch_size=16,
          class_weight=cw, callbacks=[es], verbose=0)
    return m


def net_proba(m, kind, X_test):
    X = X_test[:, :, np.newaxis] if kind == "rnn" else X_test
    return m.predict(X, verbose=0).ravel()


def metrics(y_true, y_pred, y_score):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "recall_ALL": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "recall_Normal": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precision_ALL": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
    }


# ------------------------------------------------------------------ one split per seed, shared by all models
splits = []
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)
    splits.append((seed, X_tr_p, X_te_p, y_tr, y_te))
    print(f"seed {seed}: preprocessed {X_tr_p.shape}", flush=True)

results = {}
for kind in ["random_forest", "gradient_boosting", "logistic_regression"]:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__no_smote"
        rows = []
        for seed, X_tr_p, X_te_p, y_tr, y_te in splits:
            m = fit_sklearn(kind, X_tr_p, y_tr, use_smote, seed)
            proba = m.predict_proba(X_te_p)[:, 1]
            rows.append(metrics(y_te, (proba >= 0.5).astype(int), proba))
        results[key] = rows
        aucs = [r["roc_auc"] for r in rows]
        rn = [r["recall_Normal"] for r in rows]
        ra = [r["recall_ALL"] for r in rows]
        print(f"{key}: ROC-AUC {np.mean(aucs):.4f} +- {np.std(aucs):.4f} | "
              f"recall ALL {np.mean(ra):.4f} | recall Normal {np.mean(rn):.4f}",
              flush=True)

for kind in ["fnn", "rnn"]:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__class_weight"
        rows = []
        for seed, X_tr_p, X_te_p, y_tr, y_te in splits:
            m = fit_net(kind, X_tr_p, y_tr, use_smote, seed)
            proba = net_proba(m, kind, X_te_p)
            rows.append(metrics(y_te, (proba >= 0.5).astype(int), proba))
        results[key] = rows
        aucs = [r["roc_auc"] for r in rows]
        rn = [r["recall_Normal"] for r in rows]
        ra = [r["recall_ALL"] for r in rows]
        print(f"{key}: ROC-AUC {np.mean(aucs):.4f} +- {np.std(aucs):.4f} | "
              f"recall ALL {np.mean(ra):.4f} | recall Normal {np.mean(rn):.4f}",
              flush=True)

summary = {}
for key, rows in results.items():
    summary[key] = {
        k: {"mean": round(float(np.mean([r[k] for r in rows])), 4),
            "std": round(float(np.std([r[k] for r in rows])), 4)}
        for k in ["accuracy", "roc_auc", "recall_ALL", "recall_Normal",
                  "precision_ALL"]
    }
with open(os.path.join(RESULTS, "rahi_v2_metrics.json"), "w") as f:
    json.dump({"per_seed": results, "summary": summary}, f, indent=2)
print("\nresults written to results/rahi_v2_metrics.json")
