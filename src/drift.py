"""Drift check (Day 5).

Compares an incoming sample's expression profile, on the 200
selected genes, against the training distribution, and flags
out-of-distribution samples.

Method (no model, no LLM, no API key):
- Reference: per-gene 1st and 99th percentiles across the 258
  training samples, for the 200 selected genes. Built once from the
  Rahi balanced expression table by build_reference() and stored at
  models/drift_reference.json.
- Score: for the selected genes actually measured in the incoming
  sample (never imputer-filled values), the fraction outside the
  training [p1, p99] interval.
- Flag: "out_of_distribution" when that fraction exceeds the
  threshold stored in the reference. The threshold is the 95th
  percentile of the same fraction computed over the 258 training
  samples, with a floor of 0.10, so about 5% of genuine training
  samples sit above it by construction and the flag means "further
  out than ~95% of the training data", not "impossible".
- Fewer than MIN_GENES measured selected genes -> "insufficient_data":
  drift cannot be judged from a 15-gene manual form, and the check
  says so instead of guessing.

Why percentiles, not Tukey fences: this data's per-gene spread is
enormous (median IQR ~1,400 raw units; per-sample medians run from
0.25 to 304), so Tukey fences are wider than the data and flag
nothing at all, not even a x10 shift. The [p1, p99] interval is
bounded by real training values instead.

Honest limits, verified against the training data (see
src/verify_drift.py):
- A global scale shift flags only when it pushes the sample outside
  the range the training data already spans. The training samples
  themselves cover ~3 orders of magnitude in overall scale, so a
  x10 shift flags for the high-scale samples (91/258) and a x0.1
  shift for the low-scale ones (144/258), not for all of them.
- A log2-transformed upload does NOT flag here: log2 values sit
  inside the per-gene [p1, p99] ranges. That case is caught by the
  ETL scale warning (values under 100 look log2-transformed), not
  by drift. The two checks cover different failures on purpose.
- Random/garbage input flags hard (fraction ~0.98).

Every check is logged to Postgres (drift_checks table) on a
best-effort basis, like the prediction log: a failed log never
breaks a prediction.
"""

import json
import os

import numpy as np
import pandas as pd

REPO = os.path.join(os.path.dirname(__file__), "..")
MODELS = os.path.join(REPO, "models")
RESULTS = os.path.join(REPO, "results")
DATA = os.path.join(REPO, "data", "rahi")
REFERENCE_PATH = os.path.join(MODELS, "drift_reference.json")
CHAMPION_META = os.path.join(RESULTS, "rahi_adaboost_smote_v3.json")
EXPR_FILE = "FINAL_balanced_all_expression_V2.csv"
DATABASE_URL = os.environ.get("DATABASE_URL")

MIN_GENES = 20          # fewer measured selected genes -> insufficient_data
THRESHOLD_FLOOR = 0.10  # flag threshold never goes below this

_reference = None


# ------------------------------------------------------------------ reference
def load_reference(path=REFERENCE_PATH):
    """Load the drift reference, or None if it has not been built."""
    global _reference
    if _reference is not None:
        return _reference
    if not os.path.exists(path):
        return None
    with open(path) as f:
        _reference = json.load(f)
    return _reference


def build_reference(expr_path=None, out_path=REFERENCE_PATH):
    """Compute the per-gene reference from the training table.

    Returns the reference dict and writes it to out_path.
    """
    with open(CHAMPION_META) as f:
        meta = json.load(f)
    selected = list(meta["selected_genes"])
    expr_path = expr_path or os.path.join(DATA, EXPR_FILE)
    expr = pd.read_csv(expr_path, index_col=0)
    X = expr.T  # samples x genes
    missing = [g for g in selected if g not in X.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} selected genes missing from training table")
    S = X[selected].values.astype(float)
    p1 = np.nanpercentile(S, 1, axis=0)
    med = np.nanpercentile(S, 50, axis=0)
    p99 = np.nanpercentile(S, 99, axis=0)
    # Per-training-sample out-of-interval fractions (calibration).
    outside = (S < p1) | (S > p99)
    fracs = outside.mean(axis=1)
    p95 = float(np.percentile(fracs, 95))
    threshold = max(THRESHOLD_FLOOR, p95)
    reference = {
        "n_train": int(S.shape[0]),
        "n_genes": int(len(selected)),
        "genes": selected,
        "median": [float(v) for v in med],
        "p1": [float(v) for v in p1],
        "p99": [float(v) for v in p99],
        "threshold": threshold,
        "train_fraction_p95": p95,
        "train_fraction_max": float(fracs.max()),
        "min_genes": MIN_GENES,
        "built_from": EXPR_FILE,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(reference, f, indent=2)
    return reference


# ------------------------------------------------------------------ check
def check_drift(values, reference=None):
    """values: {probe: value} for selected genes actually measured.

    Returns a drift dict with status "ok" | "out_of_distribution" |
    "insufficient_data" | "not_checked" (no reference built yet).
    """
    reference = reference or load_reference()
    if reference is None:
        return {"status": "not_checked",
                "note": "drift reference has not been built yet"}
    genes = reference["genes"]
    p1 = np.array(reference["p1"], dtype=float)
    p99 = np.array(reference["p99"], dtype=float)
    checked = 0
    outside = 0
    for i, g in enumerate(genes):
        if g not in values:
            continue
        v = values[g]
        if v is None:
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if v != v:  # NaN: not measured, never counted
            continue
        checked += 1
        if v < p1[i] or v > p99[i]:
            outside += 1
    if checked < reference.get("min_genes", MIN_GENES):
        return {"status": "insufficient_data",
                "n_genes_checked": checked,
                "min_genes": reference.get("min_genes", MIN_GENES),
                "note": ("too few selected genes measured to judge "
                         "drift; a 15-gene manual form cannot be "
                         "drift-checked")}
    fraction = outside / checked
    threshold = float(reference["threshold"])
    return {"status": ("out_of_distribution" if fraction > threshold
                       else "ok"),
            "n_genes_checked": checked,
            "n_genes_outside": outside,
            "fraction_outside": round(fraction, 4),
            "threshold": threshold}


# ------------------------------------------------------------------ logging
def ensure_drift_table(conn):
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TABLE IF NOT EXISTS drift_checks ("
            "id SERIAL PRIMARY KEY, "
            "created_at TIMESTAMPTZ DEFAULT now(), "
            "sample_id TEXT, n_genes_checked INT, "
            "fraction_outside DOUBLE PRECISION, threshold DOUBLE PRECISION, "
            "status TEXT, source TEXT)")


def log_drift(sample_id, result, source):
    """Best-effort: a failed log never breaks a prediction."""
    if not DATABASE_URL:
        return
    try:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL)
        conn.autocommit = True
        with conn.cursor() as cur:
            ensure_drift_table(conn)
            cur.execute(
                "INSERT INTO drift_checks "
                "(sample_id, n_genes_checked, fraction_outside, "
                " threshold, status, source) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (sample_id, result.get("n_genes_checked"),
                 result.get("fraction_outside"),
                 result.get("threshold"), result.get("status"), source))
        conn.close()
    except Exception as exc:  # noqa: BLE001 - logging must never break predictions
        print(f"drift log failed (prediction still returned): {exc}",
              flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        ref = build_reference()
        print(f"reference built: {ref['n_train']} training samples, "
              f"{ref['n_genes']} genes, threshold {ref['threshold']:.4f} "
              f"(train p95 {ref['train_fraction_p95']:.4f}, "
              f"max {ref['train_fraction_max']:.4f})")
    else:
        print("usage: python -m src.drift build")
