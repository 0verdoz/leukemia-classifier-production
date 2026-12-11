"""Retraining pipeline steps for the Rahi leukaemia classifier (Day 3).

Six steps, each runnable on its own so the Airflow DAG is a thin
orchestrator over code that can also be run and tested directly:

    ingest    - verify the raw files, hash them, record the dataset version
    validate  - hard checks on the dataset (src/validate.py); stops the run
                on any failure instead of training on bad data
    featurize - stratified 80/20 split, fit the preprocessing pipe on the
                train split, save transformed arrays, load the feature
                store table in Postgres
    train     - refit the champion recipe (KNNImputer -> VarianceThreshold
                -> SelectKBest 200 -> StandardScaler -> SMOTE -> AdaBoost)
                on ALL data, save the artifact (not yet registered)
    evaluate  - score the staged artifact on the held-out split and check
                it against the champion gates
    register  - if the gates passed: MLflow log + register the model and
                move the staging alias; record the run in Postgres.
                If the gates failed: record the failure, register nothing.

State is passed between steps through the run directory
(results/pipeline_runs/<run_id>/) and the Postgres tables, never
through Airflow XCom (the data is far too big for that).

Postgres (DATABASE_URL must be set, same as the Day 2 API):
  dataset_versions - one row per dataset hash seen
  training_features - one row per sample: split, subtype, label, the 200
    selected-gene values as JSONB, dataset version
  pipeline_runs    - one row per pipeline run with status + metrics

Run directly:
    venv/bin/python -m src.pipeline <step> --run-id <id>
    venv/bin/python -m src.pipeline all --run-id <id>
"""

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from etl import load_table  # noqa: E402
from validate import validate_dataset  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(REPO, "data", "rahi")
RESULTS = os.path.join(REPO, "results")
MODELS = os.path.join(REPO, "models")
RUNS = os.path.join(RESULTS, "pipeline_runs")
EXPR_FILE = "FINAL_balanced_all_expression_V2.csv"
META_FILE = "FINAL_balanced_all_metadata_V2.csv"
GENE_SPACE = os.path.join(MODELS, "rahi_gene_space.npz")
CHAMPION_META = os.path.join(RESULTS, "rahi_adaboost_smote_v3.json")
DATABASE_URL = os.environ.get("DATABASE_URL", "")
MLFLOW_MODEL_NAME = "rahi-adaboost-smote"

SEED = 42
# Champion gates: the staged model must clear these on the held-out
# split or it is not registered. Set just below the published v3 means
# (ROC-AUC 0.9834, ALL recall 0.987, Normal recall 0.80, acc 0.9654)
# so a genuine regression fails, while seed noise does not.
GATES = {"roc_auc": 0.98, "recall_ALL": 0.98, "recall_Normal": 0.75,
         "accuracy": 0.95}


def sanitize_run_id(run_id):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(run_id))


def run_dir(run_id):
    d = os.path.join(RUNS, sanitize_run_id(run_id))
    os.makedirs(d, exist_ok=True)
    return d


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def db_connect():
    """Postgres is required for this pipeline (the feature store lives
    there). Fail loudly if it is not reachable - never silently skip."""
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set")
    import psycopg2
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    return conn


def ensure_tables(conn):
    with conn.cursor() as cur:
        cur.execute(
            "CREATE TABLE IF NOT EXISTS dataset_versions ("
            "version TEXT PRIMARY KEY, expr_sha256 TEXT, meta_sha256 TEXT, "
            "n_samples INT, n_genes INT, created_at TIMESTAMPTZ DEFAULT now())")
        cur.execute(
            "CREATE TABLE IF NOT EXISTS training_features ("
            "sample_id TEXT, split TEXT, subtype TEXT, label INT, "
            "features JSONB, dataset_version TEXT, "
            "created_at TIMESTAMPTZ DEFAULT now(), "
            "PRIMARY KEY (sample_id, split, dataset_version))")
        cur.execute(
            "CREATE TABLE IF NOT EXISTS pipeline_runs ("
            "run_id TEXT PRIMARY KEY, started_at TIMESTAMPTZ DEFAULT now(), "
            "finished_at TIMESTAMPTZ, status TEXT, dataset_version TEXT, "
            "metrics JSONB, notes TEXT)")
        cur.execute(
            "CREATE TABLE IF NOT EXISTS predictions ("
            "id SERIAL PRIMARY KEY, "
            "created_at TIMESTAMPTZ DEFAULT now(), "
            "sample_id TEXT, inputs_hash TEXT, p_all DOUBLE PRECISION, "
            "call TEXT, source TEXT)")


def _load_gene_space():
    space = np.load(GENE_SPACE)
    all_genes = [str(g) for g in space["genes"]]
    medians = pd.Series(space["medians"], index=all_genes)
    train_range = (float(space["train_lo"]), float(space["train_hi"]))
    with open(CHAMPION_META) as f:
        meta = json.load(f)
    return all_genes, medians, train_range, meta


def _load_xy():
    """Raw expression (samples x genes) and labels, as the training
    scripts read them."""
    expr = pd.read_csv(os.path.join(DATA, EXPR_FILE), index_col=0)
    meta = pd.read_csv(os.path.join(DATA, META_FILE))
    meta = meta.set_index("sample_id").loc[expr.columns]
    X = expr.T.values.astype(float)
    y = (meta["subtype"].values != "Normal").astype(int)
    return expr, meta, X, y


# ------------------------------------------------------------------ steps
def ingest(run_id):
    """Verify the raw files exist, hash them, record the dataset version."""
    d = run_dir(run_id)
    expr_path = os.path.join(DATA, EXPR_FILE)
    meta_path = os.path.join(DATA, META_FILE)
    for p in (expr_path, meta_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"missing dataset file: {p}")
    manifest = {
        "run_id": run_id,
        "expression_file": EXPR_FILE,
        "metadata_file": META_FILE,
        "expr_sha256": sha256_file(expr_path),
        "meta_sha256": sha256_file(meta_path),
        "expr_bytes": os.path.getsize(expr_path),
        "meta_bytes": os.path.getsize(meta_path),
    }
    manifest["dataset_version"] = "sha256:" + manifest["expr_sha256"][:12]
    conn = db_connect()
    try:
        ensure_tables(conn)
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO dataset_versions "
                "(version, expr_sha256, meta_sha256, n_samples, n_genes) "
                "VALUES (%s, %s, %s, 258, 54675) "
                "ON CONFLICT (version) DO NOTHING",
                (manifest["dataset_version"], manifest["expr_sha256"],
                 manifest["meta_sha256"]))
    finally:
        conn.close()
    with open(os.path.join(d, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"ingest: {manifest['dataset_version']} "
          f"({manifest['expr_bytes'] / 1e6:.0f} MB expression, "
          f"{manifest['meta_bytes'] / 1e3:.0f} KB metadata)")
    return manifest


def validate(run_id):
    """Hard validation of the raw dataset; raises on any failure."""
    d = run_dir(run_id)
    all_genes, medians, train_range, meta = _load_gene_space()
    report = validate_dataset(
        os.path.join(DATA, EXPR_FILE), os.path.join(DATA, META_FILE),
        all_genes, meta["selected_genes"], medians, train_range)
    with open(os.path.join(d, "validation.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"validate: passed - {report['samples_in_file']} samples, "
          f"{report['genes_matched']} genes matched, "
          f"ALL {report['n_all']} / Normal {report['n_normal']}, "
          f"range {report['value_range']}")
    return report


def featurize(run_id):
    """80/20 stratified split (seed 42); fit the preprocessing pipe on
    train only; save transformed arrays; load the feature store."""
    from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
    from sklearn.impute import KNNImputer
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    d = run_dir(run_id)
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    expr, meta, X, y = _load_xy()
    sample_ids = list(expr.columns)
    subtypes = list(meta["subtype"].values)
    idx = np.arange(len(y))
    idx_tr, idx_te = train_test_split(
        idx, test_size=0.2, random_state=SEED, stratify=y)
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X[idx_tr], y[idx_tr])
    X_tr_p = pipe.transform(X[idx_tr])
    X_te_p = pipe.transform(X[idx_te])
    var_mask = pipe.named_steps["var"].get_support()
    sel_mask = pipe.named_steps["sel"].get_support()
    selected_genes = expr.index[var_mask][sel_mask].tolist()
    np.savez(os.path.join(d, "features.npz"),
             X_train=X_tr_p, X_test=X_te_p,
             y_train=y[idx_tr], y_test=y[idx_te],
             train_idx=idx_tr, test_idx=idx_te,
             selected_genes=np.array(selected_genes))
    # Feature store: one row per sample, the 200 selected-gene raw values.
    conn = db_connect()
    try:
        ensure_tables(conn)
        rows = 0
        train_idx_set = set(idx_tr.tolist())
        # Gene positions, computed once: list.index on 54,675 genes
        # inside the sample loop would be O(n^2).
        gene_pos = [list(expr.index).index(g) for g in selected_genes]
        with conn.cursor() as cur:
            for i, s in enumerate(sample_ids):
                split = "train" if i in train_idx_set else "test"
                # Selected genes are the 200 columns of the fitted pipe;
                # take their raw values from X by gene position.
                feats = {g: (None if not np.isfinite(X[i, p]) else float(X[i, p]))
                         for g, p in zip(selected_genes, gene_pos)}
                cur.execute(
                    "INSERT INTO training_features "
                    "(sample_id, split, subtype, label, features, "
                    "dataset_version) VALUES (%s, %s, %s, %s, %s, %s) "
                    "ON CONFLICT (sample_id, split, dataset_version) "
                    "DO UPDATE SET features = EXCLUDED.features",
                    (s, split, subtypes[i], int(y[i]),
                     json.dumps(feats), manifest["dataset_version"]))
                rows += 1
    finally:
        conn.close()
    report = {"train_samples": int(len(idx_tr)), "test_samples": int(len(idx_te)),
              "selected_genes": len(selected_genes),
              "dataset_version": manifest["dataset_version"],
              "feature_rows_written": rows}
    with open(os.path.join(d, "featurize.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"featurize: {report['train_samples']} train / "
          f"{report['test_samples']} test, {len(selected_genes)} genes, "
          f"{rows} feature rows in Postgres")
    return report


def _fit_recipe(X, y):
    """The champion recipe, exactly as src/freeze_champion.py fits it:
    KNNImputer -> VarianceThreshold -> SelectKBest 200 -> StandardScaler
    -> SMOTE -> AdaBoost(200). Returns the fitted imbalanced-learn
    Pipeline."""
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.ensemble import AdaBoostClassifier
    from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
    from sklearn.impute import KNNImputer
    from sklearn.preprocessing import StandardScaler

    full = ImbPipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
        ("model", AdaBoostClassifier(n_estimators=200, random_state=SEED)),
    ])
    full.fit(X, y)
    return full


def train(run_id):
    """Fit the champion recipe twice, same seed, same recipe:
    - artifact_eval.joblib: fit on the TRAIN split only. This is the
      model evaluate() scores, so the held-out numbers are honest.
    - artifact.joblib: fit on ALL data. This is the shippable artifact
      register() registers - the same all-data champion Day 1 froze.
    Fitting the shippable artifact on all data and then scoring it on
    a held-out split would be in-sample (it saw the test data), so the
    two fits exist for a reason: one to measure, one to ship."""
    import joblib

    d = run_dir(run_id)
    feats = np.load(os.path.join(d, "features.npz"), allow_pickle=True)
    train_idx = feats["train_idx"]
    _expr, _meta, X, y = _load_xy()
    eval_model = _fit_recipe(X[train_idx], y[train_idx])
    joblib.dump(eval_model, os.path.join(d, "artifact_eval.joblib"))
    full_model = _fit_recipe(X, y)
    artifact = os.path.join(d, "artifact.joblib")
    joblib.dump(full_model, artifact)
    # Metadata: same derivations as src/freeze_champion.py.
    _all, _med, _tr, champ_meta = _load_gene_space()
    metadata = {
        "model": "rahi_adaboost_smote_retrain",
        "run_id": run_id,
        "recipe": champ_meta["recipe"],
        "fitted_on": "all 258 Rahi samples (228 ALL / 30 Normal)",
        "threshold": 0.5,
        "n_genes_in": int(X.shape[1]),
        "n_genes_selected": 200,
        "selected_genes": champ_meta["selected_genes"],
        "top_15_genes": champ_meta["top_15_genes"],
        "artifact": artifact,
        "eval_artifact": os.path.join(d, "artifact_eval.joblib"),
        "eval_artifact_fitted_on": "train split only (206 samples) - "
                                   "for honest held-out evaluation",
    }
    with open(os.path.join(d, "artifact.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"train: staged artifact {artifact} "
          f"({os.path.getsize(artifact) / 1024:.0f} KiB) + "
          f"eval artifact (train split only)")
    return metadata


def evaluate(run_id):
    """Score the TRAIN-SPLIT artifact on the held-out split and check
    the gates. The scored model never saw the test data, so these are
    honest held-out numbers. The all-data artifact is never evaluated
    here - it saw everything, so scoring it would be in-sample."""
    import joblib
    from sklearn.metrics import (accuracy_score, precision_score,
                                 recall_score, roc_auc_score)

    d = run_dir(run_id)
    feats = np.load(os.path.join(d, "features.npz"), allow_pickle=True)
    test_idx = feats["test_idx"]
    y_test = feats["y_test"]
    _expr, _meta, X, y = _load_xy()
    artifact = joblib.load(os.path.join(d, "artifact_eval.joblib"))
    proba = artifact.predict_proba(X[test_idx])[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "recall_ALL": round(float(recall_score(y_test, pred, zero_division=0)), 4),
        "recall_Normal": round(float(recall_score(y_test, pred, pos_label=0, zero_division=0)), 4),
        "precision_ALL": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "n_test": int(len(y_test)),
    }
    failed = {k: v for k, v in GATES.items() if metrics[k] < v}
    metrics["evaluated_artifact"] = ("artifact_eval.joblib - fit on the "
                                     "train split only, never saw test data")
    metrics["gates"] = GATES
    metrics["passed"] = not failed
    metrics["failed_gates"] = failed
    with open(os.path.join(d, "evaluation.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"evaluate: ROC-AUC {metrics['roc_auc']}, ALL recall "
          f"{metrics['recall_ALL']}, Normal recall {metrics['recall_Normal']}, "
          f"acc {metrics['accuracy']} - "
          f"{'GATES PASSED' if metrics['passed'] else 'GATES FAILED: ' + str(failed)}")
    return metrics


def register(run_id):
    """If the gates passed, log to MLflow, register the model, move the
    staging alias, and record the run. If they failed, record the
    failure and register nothing."""
    import joblib

    d = run_dir(run_id)
    with open(os.path.join(d, "evaluation.json")) as f:
        metrics = json.load(f)
    with open(os.path.join(d, "manifest.json")) as f:
        manifest = json.load(f)
    conn = db_connect()
    try:
        ensure_tables(conn)
        if not metrics["passed"]:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO pipeline_runs "
                    "(run_id, finished_at, status, dataset_version, metrics, notes) "
                    "VALUES (%s, now(), 'failed_gates', %s, %s, %s) "
                    "ON CONFLICT (run_id) DO UPDATE SET finished_at = now(), "
                    "status = 'failed_gates', metrics = EXCLUDED.metrics, "
                    "notes = EXCLUDED.notes",
                    (run_id, manifest["dataset_version"],
                     json.dumps(metrics),
                     f"gates failed: {metrics['failed_gates']}"))
            print("register: SKIPPED - gates failed, nothing registered")
            return {"registered": False, "reason": metrics["failed_gates"]}

        import mlflow
        mlflow.set_tracking_uri("sqlite:///" + os.path.join(REPO, "mlflow.db"))
        mlflow.set_experiment("leukemia-classifier-rahi")
        artifact_path = os.path.join(d, "artifact.joblib")
        model = joblib.load(artifact_path)
        with mlflow.start_run(run_name=f"retrain_{sanitize_run_id(run_id)}") as run:
            mlflow.log_params({
                "model": "AdaBoost + SMOTE", "n_estimators": 200,
                "k_best_genes": 200, "smote_k_neighbors": 5,
                "imputer": "KNNImputer(k=5)", "variance_threshold": 1e-4,
                "seed": SEED, "threshold": 0.5, "n_samples_fit": 258,
                "pipeline_run_id": run_id,
                "dataset_version": manifest["dataset_version"],
            })
            mlflow.log_metrics({
                "held_out_accuracy": metrics["accuracy"],
                "held_out_roc_auc": metrics["roc_auc"],
                "held_out_recall_ALL": metrics["recall_ALL"],
                "held_out_recall_Normal": metrics["recall_Normal"],
                "held_out_precision_ALL": metrics["precision_ALL"],
            })
            mlflow.log_artifact(artifact_path, artifact_path="champion")
            model_info = mlflow.sklearn.log_model(
                model, name="model",
                skops_trusted_types=[
                    "imblearn.over_sampling._smote.base.SMOTE",
                    "imblearn.pipeline.Pipeline",
                    "sklearn.feature_selection._univariate_selection.f_classif",
                    "sklearn.tree._tree.Tree",
                ])
            mv = mlflow.register_model(model_info.model_uri,
                                       MLFLOW_MODEL_NAME)
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(MLFLOW_MODEL_NAME, "staging",
                                              mv.version)
            print(f"registered {MLFLOW_MODEL_NAME} version {mv.version}, "
                  f"alias 'staging'")
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO pipeline_runs "
                "(run_id, finished_at, status, dataset_version, metrics, notes) "
                "VALUES (%s, now(), 'registered', %s, %s, %s) "
                "ON CONFLICT (run_id) DO UPDATE SET finished_at = now(), "
                "status = 'registered', metrics = EXCLUDED.metrics, "
                "notes = EXCLUDED.notes",
                (run_id, manifest["dataset_version"], json.dumps(metrics),
                 f"model version {mv.version}, staging alias"))
        return {"registered": True, "model_version": mv.version,
                "mlflow_run_id": run.info.run_id}
    finally:
        conn.close()


STEPS = {"ingest": ingest, "validate": validate, "featurize": featurize,
         "train": train, "evaluate": evaluate, "register": register}
ORDER = ["ingest", "validate", "featurize", "train", "evaluate", "register"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=ORDER + ["all"])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    steps = ORDER if args.step == "all" else [args.step]
    for step in steps:
        print(f"== {step} (run {args.run_id}) ==", flush=True)
        STEPS[step](args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
