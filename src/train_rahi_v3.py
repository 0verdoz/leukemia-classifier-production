"""Rahi v3 - more DL, Naive Bayes, gradient-boosting cousins, ensembles.

Follow-up to v2 (champion: Gradient Boosting + SMOTE, ROC-AUC 0.975,
Normal recall 0.73). The user asked for:
- more efficient DL models (1D-CNN, LSTM, GRU, small Transformer),
- Naive Bayes,
- whether SMOTE is wise on classical models (DL "has the power to
  handle SMOTE" was his hunch - tested here, both ways, for both),
- an ensemble that "builds weak models after weak" - that IS boosting,
  so we test the boosting family properly (AdaBoost, XGBoost, LightGBM)
  plus soft-voting and stacking, and compare against the GB champion.

Protocol: IDENTICAL to v2 so the numbers compare.
- Same 5 seeds as v2: [42, 7, 123, 2024, 99]. (The v3 brief listed
  [42, 0, 1, 2, 3], but v2's script actually used [42, 7, 123, 2024, 99];
  using v2's real seeds keeps every split identical to v2.)
- Stratified 80/20 split per seed; preprocessing fit ONCE per seed and
  shared by all models: KNNImputer(k=5) -> VarianceThreshold(1e-4) ->
  SelectKBest(f_classif, 200) -> StandardScaler, all fit on train only.
- SMOTE applied to TRAINING data only, after preprocessing.
- Calls at threshold 0.5 (same as v2).

Outputs: results/rahi_v3_metrics.json + printed summary.
Refits everything from the raw CSV; never loads a .pkl.
"""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import tensorflow as tf
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import (AdaBoostClassifier,
                               HistGradientBoostingClassifier,
                               RandomForestClassifier, StackingClassifier,
                               VotingClassifier)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping

try:
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except ImportError:
    HAVE_LGBM = False
try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except ImportError:
    HAVE_XGB = False

SEEDS = [42, 7, 123, 2024, 99]  # v2's actual seeds (see docstring)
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
print(f"xgboost: {HAVE_XGB}, lightgbm: {HAVE_LGBM}", flush=True)


def preprocess(X_train, y_train, X_test):
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X_train, y_train)
    return pipe.transform(X_train), pipe.transform(X_test)


def class_weights(y_train):
    n0 = int((y_train == 0).sum())
    n1 = int((y_train == 1).sum())
    return {0: len(y_train) / (2 * n0), 1: len(y_train) / (2 * n1)}


def maybe_smote(X_train, y_train, use_smote, seed):
    if use_smote:
        return SMOTE(random_state=seed, k_neighbors=5).fit_resample(
            X_train, y_train)
    return X_train, y_train


# ------------------------------------------------------------- classical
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
    else:
        raise ValueError(kind)
    m.fit(X_tr, y_tr)
    return m


# ------------------------------------------------------------- deep learning
def build_cnn(n_features, seed):
    tf.random.set_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.Conv1D(32, 3, activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


def build_lstm(n_features, seed):
    tf.random.set_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.LSTM(32, dropout=0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


def build_gru(n_features, seed):
    tf.random.set_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(n_features, 1)),
        layers.GRU(32, dropout=0.2),
        layers.Dense(1, activation="sigmoid"),
    ])
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


def build_transformer(n_features, seed):
    tf.random.set_seed(seed)
    inp = layers.Input(shape=(n_features, 1))
    attn = layers.MultiHeadAttention(num_heads=4, key_dim=8)(inp, inp)
    x = layers.Add()([inp, attn])
    x = layers.LayerNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = models.Model(inp, out)
    m.compile(optimizer="adam", loss="binary_crossentropy", metrics=["AUC"])
    return m


BUILDERS = {"cnn1d": build_cnn, "lstm": build_lstm, "gru": build_gru,
            "transformer": build_transformer}


def fit_net(kind, X_train, y_train, use_smote, seed):
    X_tr, y_tr = maybe_smote(X_train, y_train, use_smote, seed)
    cw = None if use_smote else class_weights(y_tr)
    m = BUILDERS[kind](X_train.shape[1], seed)
    X_in = X_tr[:, :, np.newaxis]
    es = EarlyStopping(monitor="val_loss", patience=10,
                       restore_best_weights=True, verbose=0)
    m.fit(X_in, y_tr, validation_split=0.15, epochs=100, batch_size=16,
          class_weight=cw, callbacks=[es], verbose=0)
    return m


def net_proba(m, X_test):
    return m.predict(X_test[:, :, np.newaxis], verbose=0).ravel()


def metrics(y_true, y_pred, y_score):
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_score)), 4),
        "recall_ALL": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "recall_Normal": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precision_ALL": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
    }


# ------------------------------------------------------------- splits, shared
splits = []
for seed in SEEDS:
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y)
    X_tr_p, X_te_p = preprocess(X_tr, y_tr, X_te)
    splits.append((seed, X_tr_p, X_te_p, y_tr, y_te))
    print(f"seed {seed}: preprocessed {X_tr_p.shape}", flush=True)

results = {}


def run_config(key, fit_fn):
    rows = []
    for seed, X_tr_p, X_te_p, y_tr, y_te in splits:
        m, proba = fit_fn(seed, X_tr_p, y_tr, X_te_p)
        rows.append(metrics(y_te, (proba >= 0.5).astype(int), proba))
    results[key] = rows
    aucs = [r["roc_auc"] for r in rows]
    rn = [r["recall_Normal"] for r in rows]
    ra = [r["recall_ALL"] for r in rows]
    print(f"{key}: ROC-AUC {np.mean(aucs):.4f} +- {np.std(aucs):.4f} | "
          f"recall ALL {np.mean(ra):.4f} | recall Normal {np.mean(rn):.4f}",
          flush=True)


def classical_proba(kind, use_smote, seed, X_tr, y_tr, X_te):
    m = fit_classical(kind, X_tr, y_tr, use_smote, seed)
    return m, m.predict_proba(X_te)[:, 1]


def net_proba_wrap(kind, use_smote, seed, X_tr, y_tr, X_te):
    m = fit_net(kind, X_tr, y_tr, use_smote, seed)
    return m, net_proba(m, X_te)


# classical
classical = ["gaussian_nb", "adaboost", "voting", "stacking"]
if HAVE_XGB:
    classical.append("xgboost")
if HAVE_LGBM:
    classical.append("lightgbm")
for kind in classical:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__no_smote"
        run_config(key, lambda s, Xtr, ytr, Xte, kind=kind, sm=use_smote:
                   classical_proba(kind, sm, s, Xtr, ytr, Xte))

# deep learning
for kind in ["cnn1d", "lstm", "gru", "transformer"]:
    for use_smote in [False, True]:
        key = f"{kind}__smote" if use_smote else f"{kind}__class_weight"
        run_config(key, lambda s, Xtr, ytr, Xte, kind=kind, sm=use_smote:
                   net_proba_wrap(kind, sm, s, Xtr, ytr, Xte))

summary = {}
for key, rows in results.items():
    summary[key] = {
        k: {"mean": round(float(np.mean([r[k] for r in rows])), 4),
            "std": round(float(np.std([r[k] for r in rows])), 4)}
        for k in ["accuracy", "roc_auc", "recall_ALL", "recall_Normal",
                  "precision_ALL"]
    }
with open(os.path.join(RESULTS, "rahi_v3_metrics.json"), "w") as f:
    json.dump({"per_seed": results, "summary": summary}, f, indent=2)
print("\nresults written to results/rahi_v3_metrics.json")
