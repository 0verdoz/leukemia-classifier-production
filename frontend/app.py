"""Leukaemia classifier - front-end wrapper (Rahi model).

Serves the Rahi AdaBoost+SMOTE champion (the trustworthy classifier from
the comparison - NOT the TCGA model, which is a project detector) behind
a plain web page:

- Type in values for the 15 most informative genes and get a prediction
  (genes you leave blank are filled in by the pipeline's KNN imputer
  from the most similar training patients - the page says so plainly).
- Or upload a patient expression table (CSV/TSV, one row per patient) and
  get a prediction per row, via the ETL in src/etl.py.

The model is fitted in memory at startup from the Rahi data files - no
model file is loaded. The reported numbers (ROC-AUC 0.9834, ALL recall
0.987, Normal recall 0.80) come from held-out testing of this same recipe;
the served model itself is fitted on all 258 samples.

Decision threshold 0.5, the threshold the v3 numbers were measured at.
(The old 0.65 was tuned for GB; AdaBoost scores sit closer to 0.5, so
0.65 would call true ALL samples Normal - the smoke test caught this.)

Run:  venv/bin/python frontend/app.py   then open http://127.0.0.1:5000
"""

import os
import sys

import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from etl import align_to_model, load_table  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
THRESHOLD = 0.5
TOP_N = 15

app = Flask(__name__)

# ------------------------------------------------------------------ fit the champion at startup
print("loading Rahi data...", flush=True)
expr = pd.read_csv(os.path.join(BASE, "data", "rahi",
                                "FINAL_balanced_all_expression_V2.csv"),
                   index_col=0)
meta = pd.read_csv(os.path.join(BASE, "data", "rahi",
                                "FINAL_balanced_all_metadata_V2.csv"))
meta = meta.set_index("sample_id").loc[expr.columns]
X = expr.T.values.astype(float)
y = (meta["subtype"].values != "Normal").astype(int)  # 1 = ALL, 0 = Normal
print(f"data: {X.shape[0]} samples x {X.shape[1]} genes", flush=True)

pipe = Pipeline([
    ("imputer", KNNImputer(n_neighbors=5)),
    ("var", VarianceThreshold(threshold=1e-4)),
    ("sel", SelectKBest(score_func=f_classif, k=200)),
    ("scaler", StandardScaler()),
])
pipe.fit(X, y)
X_p = pipe.transform(X)
X_s, y_s = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_p, y)
model = AdaBoostClassifier(n_estimators=200, random_state=42)
model.fit(X_s, y_s)
print("champion fitted (AdaBoost + SMOTE, all 258 samples)", flush=True)

var_mask = pipe.named_steps["var"].get_support()
sel_mask = pipe.named_steps["sel"].get_support()
# NOTE: the Rahi CSV is genes x samples, so the gene names live in
# expr.index (not expr.columns, as in the TCGA files).
MODEL_GENES = expr.index[var_mask][sel_mask].tolist()
F_SCORES = pipe.named_steps["sel"].scores_[sel_mask]
top_idx = np.argsort(F_SCORES)[::-1][:TOP_N]
TOP_GENES = [(MODEL_GENES[i], float(F_SCORES[i])) for i in top_idx]
# Training medians on the raw scale, for defaults and ETL fill - for ALL
# training genes, because the pipeline expects the full 54,675-gene input
# and does its own selection down to 200 inside.
ALL_GENES = expr.index.tolist()
MEDIANS = pd.DataFrame(X, columns=expr.index).median()
TRAIN_RANGE = (float(np.nanmin(X)), float(np.nanmax(X)))

MODEL_INFO = {
    "name": "Rahi ALL classifier - AdaBoost + SMOTE",
    "samples": "258 (228 ALL across 8 subtypes / 30 Normal)",
    "genes": "200 selected from 54,675 microarray probes",
    "roc_auc": "0.9834 (held-out, 5 seeds)",
    "recall_all": "0.987",
    "recall_normal": "0.80",
    "threshold": THRESHOLD,
}


def predict_rows(aligned_df):
    """aligned_df: samples x all training genes, raw scale. Returns a list
    of dicts with the prediction, P(ALL) and the call at the threshold."""
    Xp = pipe.transform(aligned_df.values.astype(float))
    proba = model.predict_proba(Xp)[:, 1]
    out = []
    for sample, p in zip(aligned_df.index, proba):
        out.append({
            "sample": str(sample),
            "p_all": round(float(p), 4),
            "call": "ALL" if p >= THRESHOLD else "Normal",
        })
    return out


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", info=MODEL_INFO,
                           top_genes=TOP_GENES, medians=MEDIANS,
                           results=None, report=None, error=None)


@app.route("/predict", methods=["POST"])
def predict_manual():
    # Genes left blank stay NaN: the pipeline's KNN imputer fills them
    # from the most similar training patients. (Median-filling was tried
    # first and dropped - the medians are ALL-dominated, so a median-filled
    # row looks like ALL and the model called everything ALL.)
    row = pd.DataFrame(np.nan, index=["manual entry"], columns=ALL_GENES)
    filled = []
    for g, _ in TOP_GENES:
        raw = (request.form.get(f"gene_{g}", "") or "").strip()
        if raw:
            try:
                row[g] = float(raw)
                filled.append(g)
            except ValueError:
                return render_template(
                    "index.html", info=MODEL_INFO, top_genes=TOP_GENES,
                    medians=MEDIANS, results=None, report=None,
                    error=f"'{raw}' is not a number (gene {g}).")
    results = predict_rows(row)
    return render_template("index.html", info=MODEL_INFO,
                           top_genes=TOP_GENES, medians=MEDIANS,
                           results=results, report=None, error=None,
                           filled=len(filled))


@app.route("/upload", methods=["POST"])
def predict_upload():
    f = request.files.get("file")
    if f is None or f.filename == "":
        return render_template("index.html", info=MODEL_INFO,
                               top_genes=TOP_GENES, medians=MEDIANS,
                               results=None, report=None,
                               error="No file selected.")
    try:
        df = load_table(f)
        aligned, report = align_to_model(df, ALL_GENES, MODEL_GENES,
                                         MEDIANS, TRAIN_RANGE)
    except ValueError as exc:
        return render_template("index.html", info=MODEL_INFO,
                               top_genes=TOP_GENES, medians=MEDIANS,
                               results=None, report=None, error=str(exc))
    results = predict_rows(aligned)
    return render_template("index.html", info=MODEL_INFO,
                           top_genes=TOP_GENES, medians=MEDIANS,
                           results=results, report=report, error=None)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
