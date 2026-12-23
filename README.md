# Leukaemia classifier - Rahi ALL vs TCGA+GTEx AML

A Data Engineering + ML project: two leukaemia classifiers built from real
gene-expression data, compared honestly, with a front-end anyone can use
and an ETL pipeline that shapes an uploaded dataset to fit the model.

**The short version:** the Rahi classifier works (ROC-AUC 0.9834, real
signal verified). The TCGA+GTEx classifier scores a perfect 1.0000 and is
**not trustworthy** - it learned to tell the two projects apart, not
leukaemia from healthy blood. Only the Rahi model is served by the
front-end. Full comparison: [COMPARISON.md](COMPARISON.md).

## Aim - why this project exists

The aim is to build a leukaemia predictor that actually predicts
leukaemia. Abbasi et al. 2024 claimed to predict leukaemia, but their
data has no healthy controls at all - all 1,267 donors already have
ALL - so their models can only predict `tumour_confirmed`, a specimen
flag, not whether a patient has leukaemia. We proved that in a clean
reproduction, in its own repo:
[leukemia-reproduction](https://github.com/0verdoz/leukemia-reproduction).

So this project starts over on data that does have controls: Rahi
(ALL vs normal blood) here, and TCGA+GTEx (AML vs normal blood) in
[leukemia-tcga-gtex](https://github.com/0verdoz/leukemia-tcga-gtex).

Two things the results make plain. First, recall depends on the
dataset: the Rahi champion catches 80% of healthy samples (Normal
recall 0.80), while the TCGA models claim 100% - and that 100% is a
batch artefact, not biology. Second, neither dataset alone predicts
leukaemia as a whole. To do that we would need to combine different
leukaemia datasets (ALL, AML, CLL, CML and healthy controls in one
design). As it stands: this repo predicts Acute Lymphoblastic
Leukaemia (ALL); the TCGA repo predicts Acute Myeloid Leukaemia (AML).

## Quickstart - how to run

```bash
git clone https://github.com/0verdoz/leukemia-classifier-production.git
cd leukemia-classifier-production
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# Fetch the Rahi data (1.2 GB from Zenodo, md5-verified) - the data
# itself is not in this repo
venv/bin/python src/download_rahi.py

# Production service: FastAPI, frozen champion artifact, Postgres
# prediction + drift logging. Needs DATABASE_URL set (see below).
DATABASE_URL=postgresql://leukemia:leukemia@127.0.0.1:5432/leukemia \
    venv/bin/python src/api.py
# then open http://127.0.0.1:8000

# Or everything in containers (on a machine where Docker can start
# containers - see "Production notes" below):
docker compose up --build
```

The service loads the frozen champion artifact
(`models/rahi_adaboost_smote_v3.joblib`, MLflow-registered, staging
alias) instead of fitting the model in memory at startup, and logs
every prediction to Postgres. The artifact itself is not in the repo
(123 MB, over GitHub's 100 MB file limit): rebuild it after the
download with `venv/bin/python src/freeze_champion.py`, which refits
the v3 recipe from the data and registers it in MLflow. The small
runtime files the service needs (`models/rahi_gene_space.npz`,
`models/drift_reference.json`) are in the repo. The Flask front-end
(`frontend/app.py`) still exists as the original demo UI, but the
FastAPI service at :8000 is the one that serves predictions now.
`venv/bin/python demo.py` runs the full demo against a running API:
manual ALL + Normal samples with cited explanations, a 3-sample
upload, and a shifted sample that the drift check flags.

Other things you can run:

```bash
# Retrain the Rahi v2 models (same pipeline, 5 seeds)
venv/bin/python src/train_rahi_v2.py

# The v3 sweep: Naive Bayes, AdaBoost, XGBoost, LightGBM, 1D-CNN,
# LSTM, GRU, Transformer, voting and stacking
venv/bin/python src/train_rahi_v3.py

# Smoke test for the front-end (expects the app running)
venv/bin/python frontend/smoke_test.py
```

Python 3.12. The front-end needs the Rahi data downloaded first -
the app loads it at startup.

## The pipeline - Data Engineering + ML in one project

This is one pipeline, end to end: data engineering brings the data in
and shapes it, machine learning learns from it, the front-end serves
it. The same ETL that prepares the training data also prepares every
user upload, so training and serving never drift apart.

```
Zenodo download (md5-verified) ──┐
                                 ├─► ETL (load, align genes, scale check)
User upload (CSV / TSV) ─────────┘
                                 │
                                 ▼
              ML pipeline: KNN impute → variance filter
              → SelectKBest 200 → scaler → SMOTE
                                 │
                                 ▼
              model: AdaBoost + SMOTE (v3 champion)
                                 │
                                 ▼
              FastAPI service: frozen artifact, threshold 0.5
                                 │
                                 ├─► Postgres: prediction + drift log
                                 └─► extractive RAG: cited explanation
```

| Stage | What happens | Where |
|---|---|---|
| Extract | Download the Rahi data from Zenodo and verify the md5; the TCGA+GTEx data is fetched from UCSC Xena (separate repo) | `src/download_rahi.py`, TCGA repo fetch scripts |
| Transform | Align every table to the model's 54,675 genes; drop extra columns; flag log2-scale uploads; KNN-impute missing values; pick the 200 most informative genes; scale | `src/etl.py`, the pipeline in the training scripts |
| Validate | Hard checks on every load: row count, gene count, label set, value range, non-numeric share; a bad file stops the run before training | `src/validate.py`, `dags/leukemia_retrain.py` |
| Train & evaluate | 5 seeds, stratified 80/20, metrics written as JSON; a retrain only registers when the gates pass (ROC-AUC ≥ 0.98, ALL recall ≥ 0.98, Normal recall ≥ 0.75) | `src/train_rahi_v2.py`, `src/train_rahi_v3.py`, `src/pipeline.py`, `results/*.json` |
| Freeze & register | Champion saved as a versioned artifact and registered in MLflow with a staging alias; the service loads the artifact, never fits in memory | `src/freeze_champion.py`, `models/rahi_adaboost_smote_v3.joblib` |
| Serve | FastAPI service (JSON + file upload + demo UI) behind Docker, Postgres logging every prediction | `src/api.py`, `Dockerfile`, `docker-compose.yml` |
| Explain | Extractive RAG agent: cited explanations from a 19-passage corpus, no LLM, no API key | `src/explain.py`, `corpus/explain_corpus.json` |
| Monitor | Drift check on the 200 selected genes against the training distribution; out-of-distribution samples flagged and logged | `src/drift.py`, `models/drift_reference.json` |

## The two classifiers

| | Rahi (ALL) | TCGA+GTEx (AML) |
|---|---|---|
| Samples | 258 (228 ALL / 30 Normal) | 243 (173 LAML / 70 GTEx blood) |
| Platform | Microarray, 54,675 probes | RNA-seq, 60,498 Ensembl genes |
| Champion | AdaBoost + SMOTE, ROC-AUC **0.9834** | Every model ROC-AUC **1.0000** |
| Verdict | Real signal - same-study check 0.987 | Project detector - 92% of breast tumours called "leukaemia" |

Same pipeline for both (KNN imputation → variance filter → SelectKBest
200 → scaler; RF / GB / LR × SMOTE; FNN / RNN × SMOTE / class weights;
5 seeds, stratified 80/20), so the difference is the data, not the method.

The TCGA+GTEx work lives in its own repo:
[leukemia-tcga-gtex](https://github.com/0verdoz/leukemia-tcga-gtex).
The comparison itself stays here, in [COMPARISON.md](COMPARISON.md).

## Best models across v1, v2 and v3

Three rounds of training on the Rahi data, same protocol (v2 and v3 are
5-seed means; v1 was a single seed). **Best overall is AdaBoost +
SMOTE (v3)** - ROC-AUC 0.9834, ALL recall 0.987, Normal recall 0.80.
It is the only model that is top on the score and on the healthy recall
at the same time. AdaBoost without SMOTE has the top AUC (0.9848) but
catches only 67% of healthy samples. The v1 Random Forest number
(0.9891) is a single seed, and its Normal recall was 0.33 - that is why
it was never the champion.

| Model | Version | ROC-AUC | ALL recall | Normal recall |
|---|---|---|---|---|
| **AdaBoost + SMOTE** | **v3** | **0.9834** | **0.987** | **0.80** |
| AdaBoost, no SMOTE | v3 | 0.9848 | 0.987 | 0.67 |
| Random Forest, no SMOTE | v2 | 0.9826 | 0.991 | 0.47 |
| Random Forest + SMOTE | v2 | 0.9822 | 0.991 | 0.60 |
| XGBoost, no SMOTE | v3 | 0.9797 | 0.991 | 0.40 |
| Gradient Boosting + SMOTE | v2 | 0.9754 | 0.983 | 0.73 |
| Voting (RF + GB + LR) | v3 | 0.9754 | 0.978 | 0.73 |
| XGBoost + SMOTE | v3 | 0.9754 | 0.983 | 0.70 |
| Gradient Boosting | v1 | 0.9746 | 0.957 | 0.50 |
| Random Forest | v1 | 0.9891 | 1.00 | 0.33 |
| FNN | v2 | 0.8051 | 0.374 | 1.00 |
| 1D-CNN | v3 | 0.8011 | 0.374 | 1.00 |
| Naive Bayes | v3 | 0.7870 | 0.574 | 1.00 |

The deep models never got close: the best net (1D-CNN, 0.8011) is barely
better than FNN (0.8051), and they collapse to calling almost everything
Normal. The Transformer learned nothing - ROC-AUC 0.500 on all five
seeds. Full numbers: [RAHI_V3.md](RAHI_V3.md) and
`results/rahi_v3_metrics.json` (v3), `results/rahi_v2_metrics.json`
(v2), `results/rahi_v1_metrics.json` (v1). Unseen-data tests with
confusion matrices (TP, FP, TN, FN) for every model:
[EXTERNAL_TESTS.md](EXTERNAL_TESTS.md).

## The Abbasi et al. reproduction (separate repo)

A clean, from-scratch rerun of Abbasi et al. 2024 (Heliyon e25369),
predicting `tumour_confirmed` (729/538), **not** leukaemia: the paper's
data has zero healthy controls. Real numbers: RF 98.0%, best honest DT
99.2%, FNN/RNN tied 97.5%. The paper's 100% accuracy is false, its NB
73% doesn't reproduce (honest 95-96%), and its RNN code as published
would crash. It lives in a separate repo:
[leukemia-reproduction](https://github.com/0verdoz/leukemia-reproduction).

## Front-end

A Flask app serving the Rahi champion (see Quickstart above to run it).

Two ways to get a prediction:

1. **Type in a patient record** - values for the 15 most informative
   genes. Genes you leave blank are filled in from the most similar
   patients in the training data (KNN imputation).
2. **Upload a patient table** - CSV/TSV, one row per patient, first
   column the sample ID, other columns gene probe IDs. The ETL aligns it
   and reports exactly what it did.

Decision threshold 0.5, the threshold the v3 numbers were measured at.
(The old 0.65 was tuned for GB; AdaBoost scores sit closer to 0.5, so
0.65 would call true ALL samples Normal - the smoke test caught this.)
The served model is AdaBoost + SMOTE, the v3 winner (held-out ROC-AUC
0.9834, ALL recall 0.987, Normal recall 0.80). The served model itself is
fitted on all 258 samples - see [RAHI_V3.md](RAHI_V3.md).

## What the patient record actually is

The model reads **gene expression** - how strongly each gene is switched
on in a blood sample. Each number you type or upload is one gene's raw
microarray intensity, measured on a chip for one probe (for example
`214812_s_at`). In the training data these numbers run from 0 to about
415,000.

- **Where the numbers come from:** a lab that ran a gene-expression
  profile (microarray) on a blood or bone-marrow sample, or a public
  dataset record such as GEO. A routine blood test does not produce them.
- **What they are not:** not a blood count, not haemoglobin or
  white-cell count, not symptoms, not age or sex. The model cannot use
  any of those - only gene-expression numbers.
- **The scale matters:** the model was trained on raw intensities. If
  your numbers are small (roughly 0-20) they are probably
  log2-transformed - the wrong scale. The upload check flags this; do not
  convert them yourself.
- **The 15 boxes** in the manual form are the 15 most informative genes
  by F-statistic. The placeholder in each box is that gene's median in
  the training data - a reference for a typical value. Leave a box empty
  and the model fills it in from the most similar patients, but the more
  you leave blank, the less the prediction is about this patient.
- **Upload format:** CSV or TSV, one row per patient, first column the
  sample ID, other columns probe IDs. The ETL aligns your columns to the
  model's 54,675 training genes and reports matched / missing / dropped
  genes and the value range, so you can see exactly what it did.

![Front-end - home page](docs/screenshots/frontend-index.png)

![Front-end - prediction result](docs/screenshots/frontend-result.png)

**Limits, stated on the page itself:** research model, not a medical
device. ALL only - not AML, not other cancers. Trained on 258 microarray
samples; misses about 1 in 5 normal samples. Never use it for a clinical
decision.

## ETL - `src/etl.py`

Upload a dataset, transform it to fit the model, load it into the model.
Three steps, each reported so nothing happens silently:

1. **Extract** - read a CSV / TSV / gzipped table.
2. **Transform** - align columns to the model's 54,675 training genes;
   genes missing from the upload are left for the pipeline's KNN imputer
   (median-filling was tried and dropped: the medians are ALL-dominated,
   so a median-filled row looks like ALL and the model called almost
   everything ALL); extra columns are dropped. A scale check flags
   uploads that look log2-transformed - the model was trained on raw
   intensities and the ETL never silently converts scales.
3. **Load** - the aligned frame goes straight into the pipeline and the
   model, with a plain-language report of matched / missing / dropped
   genes and the value range.

## Production setup - FastAPI, Docker, Airflow, Postgres

The model is productionized, not just trained. The pieces, in the
order they were built:

1. **Frozen champion** - the fitted AdaBoost + SMOTE pipeline is a
   versioned artifact (`models/rahi_adaboost_smote_v3.joblib`),
   logged and registered in MLflow with a staging alias
   (`src/freeze_champion.py`). The service loads the artifact; it
   never fits the model in memory.
2. **Serving** - FastAPI (`src/api.py`): JSON prediction, file
   upload, demo UI, health check, recent predictions. Threshold
   0.5, confirmed by a dedicated AdaBoost sweep
   (`src/threshold_sweep.py`, `results/rahi_v3_threshold_sweep.json`).
   `Dockerfile` + `docker-compose.yml` run the API with a Postgres
   container; every prediction is logged (inputs hash, probability,
   call, timestamp).
3. **Pipeline** - Airflow DAG (`dags/leukemia_retrain.py`): ingest,
   validate, featurize, train, evaluate, register. Validation reuses
   the ETL rules and adds row-count and range checks; a bad file
   stops the run before training (`src/validate.py`,
   `src/test_validation.py` covers 7 bad-input cases). The feature
   store is Postgres (`training_features`, one row per sample, the
   200 selected genes as JSONB); datasets are versioned with DVC.
4. **Explanation** - see below.
5. **Monitoring** - see below.

## The explanation agent - extractive RAG, no LLM

`src/explain.py` + `corpus/explain_corpus.json`. After a prediction,
the agent builds a 5-statement explanation from a fixed 19-passage
corpus: the prediction itself, the strongest evidence genes in this
sample, the shared-signal caveat, how to read it, and the limits.
Every statement carries citations to the corpus passage it came
from. Retrieval is local embeddings (sentence-transformers,
`all-MiniLM-L6-v2`) with a BM25 fallback; the method used is
recorded in every explanation.

Guardrails, enforced by a fail-closed validator: it never names a
gene that is not in the corpus, every statement has a citation, and
the limits statement (research model, ALL only, misses about 1 in
5 normal samples, human review required) is in every explanation.
No LLM, no API key, no paid or free-tier service. Turn it on with
the "Include a cited explanation" checkbox, `explain=true` on the
JSON endpoints, or `POST /api/explain`.

## Drift monitoring

`src/drift.py` + `models/drift_reference.json`. For every prediction
the service compares the sample's 200 selected genes against the
training distribution (per-gene 1st and 99th percentiles across the
258 training samples). The score is the fraction of measured
selected genes outside the training [p1, p99] interval; a sample
flags `out_of_distribution` when that fraction exceeds the
threshold stored in the reference (the 95th percentile of the same
fraction over training samples, floor 0.10). Every check is logged
to Postgres (`drift_checks`).

Two honest limits: a 15-gene manual form cannot be drift-checked,
so it reports `insufficient_data` instead of guessing; and drift is
judged on the genes actually measured, never on imputer-filled
values. A global scale shift flags only when it pushes a sample
outside the range the training data already spans (training samples
cover ~3 orders of magnitude in overall scale, so a x0.1 collapse
flags for low-scale samples and a x10 shift for high-scale ones).
A log2-scale upload does not flag here; the ETL scale warning
catches that case instead. `venv/bin/python src/verify_drift.py
[--api]` runs the checks: calibration on all 258 training samples,
a x0.1 collapse, a x10 shift on a high-scale sample, and uniform
random noise all flagging, and the API end-to-end.

## Demo script

`venv/bin/python demo.py` (API running on :8000, data downloaded).
It runs the whole story: health check, a real ALL sample and a real
Normal sample with cited explanations, a 3-sample upload, and a
x0.1-collapsed sample that the drift check flags while the model still
calls it. Every prediction lands in the Postgres `predictions`
table; every drift check lands in `drift_checks`.

## Interview lines - what to say in a demo

- **The TCGA model scores 1.0000 and is not served.** It learned to
  tell the two projects apart, not leukaemia from healthy blood: its
  champion called 46 of 50 tumours from another tissue leukaemia.
  That is why only the Rahi model is served, and why the comparison
  is the point of the project.
- **The threshold moved from 0.65 to 0.5, with numbers.** 0.65 was
  tuned for Gradient Boosting; AdaBoost scores sit closer to 0.5, so
  0.65 would call true ALL samples Normal. A dedicated sweep
  (0.3-0.7, same 5-seed protocol) says 0.5 is best on accuracy
  (0.9654); 0.55 wins on balanced accuracy but misses 12 ALL cases
  instead of 3, and missing ALL is worse.
- **The top 15 genes are one signal, not 15.** They correlate at
  r 0.885-0.959 with each other (mean 0.915), recomputed from the
  training data. That is why Naive Bayes is weak here, and why the
  explanation names them as shared evidence, not independent clues.
- **Production, honestly framed.** Production-grade architecture,
  load-tested locally, no real users or traffic. The upload leg was
  unusably slow (~25 minutes per upload) because of an O(n²) gene
  alignment; it is now 0.13s with identical predictions.

## Production notes - honest limits

- `docker compose up --build` is validated as far as this machine
  allows, but containers could not be started here: the VM blocks
  the `setns` syscall Docker needs. Run the compose stack on a
  normal machine and re-run `venv/bin/python src/verify_drift.py
  --api` against it.
- No real users, no live traffic. The honest frame is
  production-grade architecture, load-tested locally.
- The TCGA+GTEx model is never served. It stays in its own repo
  for the comparison only.

## Workflow

```mermaid
flowchart LR
    A[Raw expression data] --> B[ETL load and align genes]
    B --> C[Pipeline KNN impute and select 200 genes]
    C --> D[Model AdaBoost plus SMOTE]
    D --> E[Front-end type values or upload a table]
    E --> F[Prediction ALL or Normal]
```

## Use case

```mermaid
flowchart TD
    U[User with a patient record] --> A[Type in 15 gene values]
    U --> B[Upload a CSV or TSV table]
    A --> C[Front-end]
    B --> D[ETL align and report]
    D --> C
    C --> E[Pipeline and Rahi champion]
    E --> F[Prediction and P ALL]
    F --> U
```

## Sequence - an upload prediction

```mermaid
sequenceDiagram
    participant U as User
    participant F as Front-end
    participant E as ETL
    participant P as Pipeline
    participant M as Model AdaBoost plus SMOTE
    U->>F: Upload CSV of patients and genes
    F->>E: load table and align to model
    E-->>F: aligned frame and report
    F->>P: transform impute select 200 scale
    P->>M: predict probability
    M-->>F: P ALL per patient
    F-->>U: table sample P ALL call and ETL report
```

## Prediction flow

```mermaid
flowchart TD
    A[Input 15 typed genes or uploaded table] --> B{Genes missing}
    B -->|Yes| C[KNN imputer fills them from similar patients]
    B -->|No| D[Select 200 genes and scale]
    C --> D
    D --> E[AdaBoost plus SMOTE gives P ALL]
    E --> F{P ALL at least 0.5}
    F -->|Yes| G[Call ALL]
    F -->|No| H[Call Normal]
```

## Project layout

```
leukemia-classifier-production/
├── README.md                  this file
├── COMPARISON.md              Rahi vs TCGA+GTEx, pros/cons, why either works better
├── RAHI_DEEP_DIVE.md          Rahi deep-dive findings
├── RAHI_V3.md                 v3 sweep: AdaBoost champion, new DL models, SMOTE verdict
├── EXTERNAL_TESTS.md          unseen-data tests, confusion matrices for every model
├── NOTES.md                   build notes (datasets, licenses, pipeline plan)
├── GENERAL_LEUKEMIA_SCOPE.md  draft scope: leukaemia in general via MILE (not started)
├── demo.py                    full demo: health, manual samples, upload, drift flag
├── Dockerfile                 FastAPI image (python:3.12-slim)
├── docker-compose.yml         API + Postgres (prediction + drift logging)
├── requirements.txt
├── requirements-api.txt       API-only deps, pinned to the verified versions
├── .gitignore
├── src/
│   ├── download_rahi.py     fetch the Rahi data from Zenodo, verify md5
│   ├── train_rahi.py        Rahi v1
│   ├── train_rahi_v2.py     Rahi v2: FNN/RNN, SMOTE, KNN imputation
│   ├── train_rahi_v3.py     Rahi v3: NB, AdaBoost, XGBoost, LightGBM, CNN/LSTM/GRU,
│   │                        Transformer, voting, stacking
│   ├── evaluate_rahi.py     Rahi deep dive
│   ├── compute_confusion.py confusion matrices, held-out + LOGO
│   ├── etl.py               upload → align → report
│   ├── validate.py          hard checks on every load (row/gene count,
│   │                        range, labels, non-numeric share)
│   ├── test_validation.py   7 bad-input cases the validation must catch
│   ├── freeze_champion.py   versioned artifact + MLflow register + staging
│   ├── threshold_sweep.py   dedicated AdaBoost sweep, 0.3-0.7 (0.5 confirmed)
│   ├── make_gene_space.py   gene list + per-gene medians for the API image
│   ├── pipeline.py          ingest → validate → featurize → train →
│   │                        evaluate → register (also run by the DAG)
│   ├── api.py               FastAPI service: predict, upload, explain,
│   │                        health, Postgres logging, drift on every row
│   ├── explain.py           extractive RAG agent: cited explanations,
│   │                        no LLM, no API key
│   ├── build_corpus.py      rebuilds the explanation corpus
│   ├── verify_explain.py    end-to-end explanation checks (25 checks)
│   ├── drift.py             drift check + reference build + Postgres log
│   └── verify_drift.py      drift checks: calibration, shifted samples, API
├── dags/
│   └── leukemia_retrain.py  Airflow DAG: ingest → validate → featurize →
│                            train → evaluate → register
├── corpus/
│   ├── explain_corpus.json  19 passages: the only text the agent may quote
│   └── gene_annotations.json  probe → gene mapping + NCBI summaries
├── models/
│   ├── rahi_adaboost_smote_v3.joblib  frozen champion (MLflow-registered)
│   ├── rahi_gene_space.npz  54,675 probes + per-gene medians + range
│   ├── drift_reference.json per-gene Q1/median/Q3 + flag threshold
│   └── explain_embeddings.npz  cached corpus embeddings (build artifact)
├── frontend/
│   ├── app.py               Flask app (original demo UI)
│   ├── smoke_test.py        end-to-end test: manual + upload paths
│   └── templates/ + static/ the page
├── data/
│   └── rahi/                Rahi expression + metadata (CC-BY-NC-ND: code only in repo)
└── results/
    ├── rahi_v2_metrics.json   Rahi v2 numbers (5 seeds)
    ├── rahi_v3_metrics.json   Rahi v3 numbers (5 seeds)
    ├── rahi_deepdive.json     Rahi deep dive
    ├── rahi_adaboost_smote_v3.json  champion metadata + top-15 genes
    ├── rahi_v3_threshold_sweep.json  dedicated AdaBoost sweep
    ├── confusion_matrices.json TP/FP/TN/FN, held-out + LOGO
    └── *_model.pkl            saved champion models (not in the repo)
```

## Data notes

- Rahi 2025 (Zenodo 17008431): CC-BY-NC-ND 4.0 - non-commercial, no
  derivatives. The repo carries code + download instructions + citation
  only, never the data or modified versions.
- TCGA+GTEx now lives in its own repo:
  [leukemia-tcga-gtex](https://github.com/0verdoz/leukemia-tcga-gtex).
  Its model is kept for the comparison only. It must not be served as
  a leukaemia predictor.
```

## How to run

See [Quickstart - how to run](#quickstart--how-to-run) at the top:
clone, install, download the data, run the front-end.


```

## License

The code in this repository, and any model weights released with it, are available under the MIT License (see LICENSE). The datasets are not covered by this license: the Rahi et al. gene-expression data (Zenodo) remains under its original provider's terms.
