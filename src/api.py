"""Leukaemia classifier - FastAPI service (Rahi model).

Day 2 of the finish-two-projects-this-week plan (Fri 11 Dec 2026).

Serves the frozen Rahi AdaBoost+SMOTE champion (NOT the TCGA model,
which is a project detector) behind one service:

- GET /            demo UI (same page as the Flask front end, same form)
- POST /predict    manual form: 15 top-gene values -> prediction
- POST /upload     file upload: CSV/TSV table -> predictions + ETL report
- POST /api/predict        JSON: {"genes": {probe: value}} -> prediction
- POST /api/predict/upload multipart file -> predictions + ETL report
- GET  /health     liveness + model info + DB status
- GET  /api/predictions    recent logged predictions (from Postgres)

The model is loaded from the frozen artifact
(models/rahi_adaboost_smote_v3.joblib) - it is NOT fitted in memory
at startup. The gene space (54,675 probe IDs, per-gene medians,
training value range) comes from models/rahi_gene_space.npz, built by
src/make_gene_space.py so the 1.4 GB data directory stays out of the
Docker image.

Every prediction is logged to Postgres (inputs hash, probability,
call, timestamp) when DATABASE_URL is set. Logging is best-effort:
a prediction is still returned if the database is down.

Decision threshold 0.5, the threshold the v3 numbers were measured at.

Run locally:  venv/bin/python src/api.py   then open http://127.0.0.1:8000
Run in Docker: docker compose up --build
"""

import hashlib
import io
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from etl import align_to_model, load_table  # noqa: E402
from drift import check_drift, load_reference, log_drift  # noqa: E402

# ------------------------------------------------------------------ explanation agent (Day 4, lazy)
_explainer = None


def get_explainer():
    """Build the extractive RAG explainer on first use (loading the
    local embedding model is slow and heavy, so it does not happen
    at service startup)."""
    global _explainer
    if _explainer is None:
        from explain import Explainer
        _explainer = Explainer()
    return _explainer


def explain_prediction(sample_id, p_all, call, gene_values, drift=None):
    """gene_values: {probe: value} for the top-15 probes actually
    provided (not imputer-filled). drift: the drift dict for this
    sample, or None. Returns the explanation dict, or None if the
    agent cannot run."""
    try:
        return get_explainer().explain(
            sample_id, p_all, call, gene_values, MEDIAN_MAP, drift=drift)
    except Exception as exc:  # noqa: BLE001 - explanation never breaks predictions
        print(f"explanation failed (prediction still returned): {exc}",
              flush=True)
        return None


def drift_for_row(row_values, sample_id, source):
    """Drift check for one aligned row (values: {probe: value} for
    genes actually measured, NaN excluded). Logs to Postgres and
    returns the drift dict."""
    reference = load_reference()
    result = check_drift(row_values, reference)
    log_drift(sample_id, result, source)
    return result

REPO = os.path.join(os.path.dirname(__file__), "..")
MODELS = os.path.join(REPO, "models")
RESULTS = os.path.join(REPO, "results")
FRONTEND = os.path.join(REPO, "frontend")
ARTIFACT = os.path.join(MODELS, "rahi_adaboost_smote_v3.joblib")
GENE_SPACE = os.path.join(MODELS, "rahi_gene_space.npz")
METADATA = os.path.join(RESULTS, "rahi_adaboost_smote_v3.json")
DATABASE_URL = os.environ.get("DATABASE_URL", "")

app = FastAPI(title="Leukaemia classifier - Rahi ALL model")
app.mount("/static", StaticFiles(directory=os.path.join(FRONTEND, "static")),
          name="static")
templates = Jinja2Templates(directory=os.path.join(FRONTEND, "templates"))

# ------------------------------------------------------------------ load once at startup
print("loading champion artifact...", flush=True)
pipeline = joblib.load(ARTIFACT)
with open(METADATA) as f:
    META = json.load(f)
THRESHOLD = float(META["threshold"])
MODEL_GENES = list(META["selected_genes"])
TOP_GENES = [(t["gene"], float(t["f_score"])) for t in META["top_15_genes"]]
space = np.load(GENE_SPACE)
ALL_GENES = [str(g) for g in space["genes"]]
MEDIANS = pd.Series(space["medians"], index=ALL_GENES)
TRAIN_RANGE = (float(space["train_lo"]), float(space["train_hi"]))
MEDIAN_MAP = {g: float(MEDIANS[g]) for g, _ in TOP_GENES}
print(f"champion loaded: {META['model']} | threshold {THRESHOLD} | "
      f"{len(ALL_GENES)} genes in, {len(MODEL_GENES)} selected", flush=True)

HELD_OUT = META["held_out_metrics_5_seeds_mean"]
MODEL_INFO = {
    "name": "Rahi ALL classifier - AdaBoost + SMOTE",
    "samples": "258 (228 ALL across 8 subtypes / 30 Normal)",
    "genes": "200 selected from 54,675 microarray probes",
    "roc_auc": f"{HELD_OUT['roc_auc']:.4f} (held-out, 5 seeds)",
    "recall_all": f"{HELD_OUT['recall_ALL']:.3f}",
    "recall_normal": f"{HELD_OUT['recall_Normal']:.2f}",
    "threshold": THRESHOLD,
}

# ------------------------------------------------------------------ Postgres logging (best-effort)
_db_conn = None


def db_connect():
    """Connect once; return None (and stay None) if the DB is down."""
    global _db_conn
    if _db_conn is not None:
        return _db_conn
    if not DATABASE_URL:
        return None
    try:
        import psycopg2
        _db_conn = psycopg2.connect(DATABASE_URL)
        _db_conn.autocommit = True
        with _db_conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "id SERIAL PRIMARY KEY, "
                "created_at TIMESTAMPTZ DEFAULT now(), "
                "sample_id TEXT, inputs_hash TEXT, p_all DOUBLE PRECISION, "
                "call TEXT, source TEXT)")
        print("Postgres connected: prediction logging on", flush=True)
    except Exception as exc:  # noqa: BLE001 - logging must never break predictions
        print(f"Postgres unavailable, logging off: {exc}", flush=True)
        _db_conn = None
    return _db_conn


def log_prediction(sample_id, inputs_hash, p_all, call, source):
    conn = db_connect()
    if conn is None:
        return
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO predictions "
                "(sample_id, inputs_hash, p_all, call, source) "
                "VALUES (%s, %s, %s, %s, %s)",
                (sample_id, inputs_hash, p_all, call, source))
    except Exception as exc:  # noqa: BLE001 - logging must never break predictions
        print(f"prediction log failed (prediction still returned): {exc}",
              flush=True)


def row_hash(values):
    """Short deterministic hash of one aligned row, for the audit log."""
    arr = np.ascontiguousarray(np.asarray(values, dtype=float))
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------ prediction core
def predict_rows(aligned_df, source):
    """aligned_df: samples x all training genes, raw scale. Returns a
    list of dicts and logs each prediction to Postgres. Each result
    also carries its drift check, computed from the genes actually
    measured in that sample (never imputer-filled values)."""
    proba = pipeline.predict_proba(aligned_df.values.astype(float))[:, 1]
    selected = set(MODEL_GENES)
    out = []
    for sample, p, row in zip(aligned_df.index, proba,
                              aligned_df.values):
        p = float(p)
        call = "ALL" if p >= THRESHOLD else "Normal"
        measured = {g: float(v) for g, v in zip(ALL_GENES, row)
                    if g in selected and v == v}
        drift = drift_for_row(measured, str(sample), source)
        out.append({"sample": str(sample), "p_all": round(p, 4),
                    "call": call, "drift": drift})
        log_prediction(str(sample), row_hash(row), p, call, source)
    return out


def predict_from_values(values, sample_id="manual entry"):
    """values: {probe_id: number} for any subset of genes. Everything
    else stays NaN for the pipeline's KNN imputer."""
    row = pd.DataFrame(np.nan, index=[sample_id], columns=ALL_GENES)
    for g, v in values.items():
        if g in row.columns:
            row[g] = float(v)
    aligned, report = align_to_model(row, ALL_GENES, MODEL_GENES,
                                     MEDIANS, TRAIN_RANGE)
    return predict_rows(aligned, "json"), report


def _url_for(name, **params):
    """Flask-style url_for for the shared template: the template calls
    url_for('static', filename='style.css'), but Starlette's static
    route takes `path`, not `filename`. Translate it here instead of
    editing the template the Flask app also uses."""
    if name == "static":
        return "/static/" + params.get("filename", params.get("path", ""))
    return "/" + name


def render(request, results=None, report=None, error=None, filled=None,
           explanations=None):
    return templates.TemplateResponse(
        request, "index.html",
        {"request": request, "info": MODEL_INFO, "top_genes": TOP_GENES,
         "medians": MEDIAN_MAP, "results": results, "report": report,
         "error": error, "filled": filled, "url_for": _url_for,
         "explanations": explanations})


# ------------------------------------------------------------------ demo UI (same page as the Flask front end)
@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return render(request)


@app.post("/predict", response_class=HTMLResponse)
async def predict_manual(request: Request):
    form = await request.form()
    values = {}
    filled = 0
    for g, _ in TOP_GENES:
        raw = (form.get(f"gene_{g}", "") or "").strip()
        if raw:
            try:
                values[g] = float(raw)
                filled += 1
            except ValueError:
                return render(request, error=f"'{raw}' is not a number "
                                             f"(gene {g}).")
    results, _ = predict_from_values(values)
    explanations = None
    if form.get("explain"):
        explanations = [
            explain_prediction(results[0]["sample"], results[0]["p_all"],
                               results[0]["call"], values,
                               drift=results[0]["drift"])]
    return render(request, results=results, filled=filled,
                  explanations=explanations)


def _read_upload(upload: UploadFile):
    """Read an uploaded table, honouring .gz by filename (a BytesIO
    has no name for pandas to infer compression from)."""
    raw = upload.file.read()
    if upload.filename and upload.filename.lower().endswith(".gz"):
        import gzip
        raw = gzip.decompress(raw)
    return load_table(io.BytesIO(raw))


@app.post("/upload", response_class=HTMLResponse)
async def predict_upload(request: Request, file: UploadFile = File(...)):
    if not file.filename:
        return render(request, error="No file selected.")
    try:
        df = _read_upload(file)
        aligned, report = align_to_model(df, ALL_GENES, MODEL_GENES,
                                         MEDIANS, TRAIN_RANGE)
    except ValueError as exc:
        return render(request, error=str(exc))
    results = predict_rows(aligned, "upload")
    explanations = None
    form = await request.form()
    if form.get("explain"):
        explanations = []
        for r, (_, row) in zip(results, aligned.iterrows()):
            vals = {g: float(row[g]) for g, _ in TOP_GENES
                    if g in aligned.columns
                    and not pd.isna(row[g])}
            explanations.append(explain_prediction(
                r["sample"], r["p_all"], r["call"], vals,
                drift=r["drift"]))
    return render(request, results=results, report=report,
                  explanations=explanations)


# ------------------------------------------------------------------ JSON API
@app.post("/api/predict")
async def api_predict(payload: dict):
    genes = payload.get("genes") or {}
    if not isinstance(genes, dict) or not genes:
        return JSONResponse(
            {"error": "send {\"genes\": {probe_id: value, ...}}"},
            status_code=400)
    try:
        values = {str(k): float(v) for k, v in genes.items()}
    except (TypeError, ValueError):
        return JSONResponse({"error": "gene values must be numbers"},
                            status_code=400)
    sample_id = str(payload.get("sample_id", "manual entry"))
    results, report = predict_from_values(values, sample_id)
    out = {"model": META["model"], "threshold": THRESHOLD,
           "results": results, "report": report}
    if payload.get("explain"):
        top_values = {g: v for g, v in values.items()
                      if g in dict(TOP_GENES)}
        out["explanation"] = explain_prediction(
            results[0]["sample"], results[0]["p_all"], results[0]["call"],
            top_values, drift=results[0]["drift"])
    return out


@app.post("/api/explain")
async def api_explain(payload: dict):
    """Prediction plus a cited extractive explanation.

    Body: {"genes": {probe_id: value, ...}, "sample_id": "..."}.
    Only the top-15 probes actually provided are used as evidence;
    anything the imputer fills in is never named. No LLM, no API key.
    """
    genes = payload.get("genes") or {}
    if not isinstance(genes, dict) or not genes:
        return JSONResponse(
            {"error": "send {\"genes\": {probe_id: value, ...}}"},
            status_code=400)
    try:
        values = {str(k): float(v) for k, v in genes.items()}
    except (TypeError, ValueError):
        return JSONResponse({"error": "gene values must be numbers"},
                            status_code=400)
    sample_id = str(payload.get("sample_id", "manual entry"))
    results, report = predict_from_values(values, sample_id)
    top_values = {g: v for g, v in values.items()
                  if g in dict(TOP_GENES)}
    explanation = explain_prediction(
        results[0]["sample"], results[0]["p_all"], results[0]["call"],
        top_values, drift=results[0]["drift"])
    return {"model": META["model"], "threshold": THRESHOLD,
            "results": results, "report": report,
            "explanation": explanation}


@app.post("/api/predict/upload")
async def api_predict_upload(file: UploadFile = File(...),
                             explain: bool = False):
    if not file.filename:
        return JSONResponse({"error": "No file selected."}, status_code=400)
    try:
        df = _read_upload(file)
        aligned, report = align_to_model(df, ALL_GENES, MODEL_GENES,
                                         MEDIANS, TRAIN_RANGE)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    results = predict_rows(aligned, "upload")
    out = {"model": META["model"], "threshold": THRESHOLD,
           "results": results, "report": report}
    if explain:
        explanations = []
        for r, (_, row) in zip(results, aligned.iterrows()):
            vals = {g: float(row[g]) for g, _ in TOP_GENES
                    if g in aligned.columns
                    and not pd.isna(row[g])}
            explanations.append(explain_prediction(
                r["sample"], r["p_all"], r["call"], vals,
                drift=r["drift"]))
        out["explanations"] = explanations
    return out


@app.get("/health")
def health():
    conn = db_connect()
    reference = load_reference()
    return {"status": "ok", "model": META["model"],
            "threshold": THRESHOLD,
            "genes_in": len(ALL_GENES),
            "genes_selected": len(MODEL_GENES),
            "db": "connected" if conn is not None else "unavailable",
            "drift": ("ready" if reference is not None
                      else "reference not built")}


@app.get("/api/predictions")
def recent_predictions(limit: int = 20):
    conn = db_connect()
    if conn is None:
        return {"predictions": [], "db": "unavailable"}
    with conn.cursor() as cur:
        cur.execute("SELECT created_at, sample_id, inputs_hash, p_all, "
                    "call, source FROM predictions "
                    "ORDER BY id DESC LIMIT %s", (max(1, min(limit, 100)),))
        rows = cur.fetchall()
    return {"predictions": [
        {"created_at": str(r[0]), "sample_id": r[1], "inputs_hash": r[2],
         "p_all": r[3], "call": r[4], "source": r[5]} for r in rows],
        "db": "connected"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
