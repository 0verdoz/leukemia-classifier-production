"""Freeze the Rahi v3 champion (AdaBoost + SMOTE) as a versioned artifact.

Day 1 of the finish-two-projects-this-week plan (Fri 11 Dec 2026).

What this does:
1. Refits the champion recipe on ALL 258 Rahi samples, exactly as
   frontend/app.py fits it in memory at startup (seed 42):
   KNNImputer(k=5) -> VarianceThreshold(1e-4) ->
   SelectKBest(f_classif, k=200) -> StandardScaler -> SMOTE(k=5) ->
   AdaBoost(n_estimators=200).
   The fit is done twice - once the manual way (app.py) and once as a
   single imbalanced-learn Pipeline - and the two must agree exactly.
   The Pipeline is the artifact: one fitted object that serves.
2. Dumps it to models/rahi_adaboost_smote_v3.joblib with a metadata
   JSON in results/rahi_adaboost_smote_v3.json (tracked; the binary is
   gitignored, same convention as the v1 pickle).
3. Logs an MLflow run (experiment "leukemia-classifier-rahi") with the
   published v3 held-out metrics (read from results/rahi_v3_metrics.json,
   NOT hardcoded), logs the artifact files, logs the Pipeline as an
   MLflow sklearn model, registers it as "rahi-adaboost-smote" and
   points the "staging" alias at the new version.

It does NOT change frontend/app.py or the served model's behaviour.
The served model is still fitted in memory at startup; Day 2 wires
the service to this artifact.

Run:  venv/bin/python src/freeze_champion.py   (from the repo root)
"""

import json
import os
import platform
import sys

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(REPO, "data", "rahi")
RESULTS = os.path.join(REPO, "results")
MODELS = os.path.join(REPO, "models")
os.makedirs(MODELS, exist_ok=True)

SEED = 42
THRESHOLD = 0.5
ARTIFACT_NAME = "rahi_adaboost_smote_v3"
MODEL_NAME = "rahi-adaboost-smote"


def main():
    import sklearn
    import imblearn

    expr = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
                       index_col=0)
    meta = pd.read_csv(os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))
    meta = meta.set_index("sample_id").loc[expr.columns]
    X = expr.T.values.astype(float)
    y = (meta["subtype"].values != "Normal").astype(int)  # 1 = ALL, 0 = Normal
    print(f"data: {X.shape[0]} samples x {X.shape[1]} genes | "
          f"ALL {int(y.sum())} / Normal {int((y == 0).sum())}", flush=True)

    # --- 1. fit the manual way (exactly frontend/app.py) ----------------
    pipe = Pipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
    ])
    pipe.fit(X, y)
    X_p = pipe.transform(X)
    X_s, y_s = SMOTE(random_state=SEED, k_neighbors=5).fit_resample(X_p, y)
    model = AdaBoostClassifier(n_estimators=200, random_state=SEED)
    model.fit(X_s, y_s)
    print("manual fit done (app.py recipe)", flush=True)

    # --- 2. fit the same recipe as ONE imbalanced-learn Pipeline --------
    full = ImbPipeline([
        ("imputer", KNNImputer(n_neighbors=5)),
        ("var", VarianceThreshold(threshold=1e-4)),
        ("sel", SelectKBest(score_func=f_classif, k=200)),
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
        ("model", AdaBoostClassifier(n_estimators=200, random_state=SEED)),
    ])
    full.fit(X, y)
    print("pipeline fit done", flush=True)

    # --- 3. the two fits must agree exactly -----------------------------
    p_manual = model.predict_proba(X_p)[:, 1]
    p_pipe = full.predict_proba(X)[:, 1]
    max_diff = float(np.max(np.abs(p_manual - p_pipe)))
    print(f"max |P_manual - P_pipeline| on training data: {max_diff:.2e}")
    assert max_diff < 1e-9, "pipeline fit differs from app.py recipe!"

    # --- 4. metadata (same derivations as frontend/app.py) --------------
    var_mask = pipe.named_steps["var"].get_support()
    sel_mask = pipe.named_steps["sel"].get_support()
    model_genes = expr.index[var_mask][sel_mask].tolist()
    f_scores = pipe.named_steps["sel"].scores_[sel_mask]
    top_idx = np.argsort(f_scores)[::-1][:15]
    top_15 = [{"gene": model_genes[i], "f_score": float(f_scores[i])}
              for i in top_idx]

    with open(os.path.join(RESULTS, "rahi_v3_metrics.json")) as f:
        v3 = json.load(f)
    held_out = v3["summary"]["adaboost__smote"]
    held_out_mean = {k: v["mean"] for k, v in held_out.items()}
    held_out_std = {k: v["std"] for k, v in held_out.items()}

    metadata = {
        "model": ARTIFACT_NAME,
        "version": "v3",
        "recipe": ("KNNImputer(k=5) -> VarianceThreshold(1e-4) -> "
                   "SelectKBest(f_classif, k=200) -> StandardScaler -> "
                   "SMOTE(k_neighbors=5, random_state=42) -> "
                   "AdaBoostClassifier(n_estimators=200, random_state=42)"),
        "fitted_on": "all 258 Rahi samples (228 ALL / 30 Normal)",
        "threshold": THRESHOLD,
        "held_out_metrics_5_seeds_mean": held_out_mean,
        "held_out_metrics_5_seeds_std": held_out_std,
        "held_out_protocol": "5 seeds [42, 7, 123, 2024, 99], stratified 80/20, "
                             "preprocessing fit on train only, SMOTE on train only",
        "n_genes_in": int(X.shape[1]),
        "n_genes_selected": len(model_genes),
        "selected_genes": model_genes,
        "top_15_genes": top_15,
        "artifact": f"models/{ARTIFACT_NAME}.joblib",
        "data_files": ["FINAL_balanced_all_expression_V2.csv",
                       "FINAL_balanced_all_metadata_V2.csv"],
        "python": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "imbalanced_learn_version": imblearn.__version__,
    }

    # --- 5. dump the artifact + metadata --------------------------------
    joblib_path = os.path.join(MODELS, f"{ARTIFACT_NAME}.joblib")
    joblib.dump(full, joblib_path)
    meta_path = os.path.join(RESULTS, f"{ARTIFACT_NAME}.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"artifact: {joblib_path} "
          f"({os.path.getsize(joblib_path) / 1024:.0f} KiB)", flush=True)
    print(f"metadata: {meta_path}", flush=True)

    # --- 6. reload check: the artifact on disk must reproduce the fit ---
    reloaded = joblib.load(joblib_path)
    p_reload = reloaded.predict_proba(X)[:, 1]
    max_diff_reload = float(np.max(np.abs(p_manual - p_reload)))
    print(f"max |P_manual - P_reloaded| : {max_diff_reload:.2e}")
    assert max_diff_reload < 1e-9, "reloaded artifact differs from fit!"

    # --- 7. MLflow: log run, artifact, model, register as staging -------
    import mlflow

    # MLflow 3.x: the plain file store is in maintenance mode, so the
    # local tracking backend is SQLite (recommended path); artifacts
    # still land under ./mlruns.
    mlflow.set_tracking_uri(
        "sqlite:///" + os.path.join(REPO, "mlflow.db"))
    mlflow.set_experiment("leukemia-classifier-rahi")
    registry_ok = False
    with mlflow.start_run(run_name=f"{ARTIFACT_NAME}_champion") as run:
        mlflow.log_params({
            "model": "AdaBoost + SMOTE",
            "n_estimators": 200,
            "k_best_genes": 200,
            "smote_k_neighbors": 5,
            "imputer": "KNNImputer(k=5)",
            "variance_threshold": 1e-4,
            "seed": SEED,
            "threshold": THRESHOLD,
            "n_samples_fit": int(X.shape[0]),
            "n_all": int(y.sum()),
            "n_normal": int((y == 0).sum()),
            "n_genes_in": int(X.shape[1]),
            "fitted_on": "all 258 samples",
            "held_out_protocol": "5 seeds, stratified 80/20",
        })
        # Held-out means from the published v3 run (not the fitted artifact).
        mlflow.log_metrics({
            "held_out_accuracy": held_out_mean["accuracy"],
            "held_out_roc_auc": held_out_mean["roc_auc"],
            "held_out_recall_ALL": held_out_mean["recall_ALL"],
            "held_out_recall_Normal": held_out_mean["recall_Normal"],
            "held_out_precision_ALL": held_out_mean["precision_ALL"],
        })
        mlflow.log_artifact(joblib_path, artifact_path="champion")
        mlflow.log_artifact(meta_path, artifact_path="champion")
        print(f"mlflow run: {run.info.run_id}", flush=True)
        try:
            # MLflow 3.x saves sklearn models via skops and refuses types
            # it does not trust by default. The four types below are all
            # from sklearn / imbalanced-learn, in a model we fitted
            # ourselves from our own data minutes ago in this same
            # script, so they are named explicitly here. Nothing else
            # is trusted.
            model_info = mlflow.sklearn.log_model(
                full, name="model",
                skops_trusted_types=[
                    "imblearn.over_sampling._smote.base.SMOTE",
                    "imblearn.pipeline.Pipeline",
                    "sklearn.feature_selection._univariate_selection.f_classif",
                    "sklearn.tree._tree.Tree",
                ])
            mv = mlflow.register_model(model_info.model_uri, MODEL_NAME)
            client = mlflow.MlflowClient()
            client.set_registered_model_alias(MODEL_NAME, "staging",
                                              mv.version)
            print(f"registered model {MODEL_NAME} version {mv.version}, "
                  f"alias 'staging'", flush=True)
            registry_ok = True
        except Exception as exc:  # noqa: BLE001 - report, do not hide
            print(f"MLFLOW MODEL REGISTRATION FAILED: {exc!r}", flush=True)
            print("Artifact + metrics are still logged; "
                  "registration did not happen.", flush=True)

    print("\nFREEZE COMPLETE" if registry_ok else
          "\nFREEZE PARTIAL: artifact + metrics logged, "
          "model registration FAILED (see above)")
    return 0 if registry_ok else 2


if __name__ == "__main__":
    sys.exit(main())
