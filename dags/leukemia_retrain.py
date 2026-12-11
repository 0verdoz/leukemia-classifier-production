"""Airflow DAG: retrain the Rahi leukaemia classifier (Day 3).

Runs the six pipeline steps in src/pipeline.py in order:
ingest -> validate -> featurize -> train -> evaluate -> register.

Each step is a PythonOperator over a function that does real work on
the real data and records its state in the run directory
(results/pipeline_runs/<run_id>/) and in Postgres - never XCom.
If validation fails, the run stops there and no model is trained.
If the evaluation gates fail, the register step records the failure
and registers nothing.

Schedule: none - this runs on demand when a new dataset lands.
DATABASE_URL must be set in the Airflow environment (same Postgres
the Day 2 API logs predictions to).

Run once, end to end:
    export AIRFLOW_HOME=$REPO/airflow_home
    export AIRFLOW__CORE__DAGS_FOLDER=$REPO/dags
    export DATABASE_URL=postgresql://leukemia:leukemia123@127.0.0.1:5432/leukemia
    airflow dags test leukemia_retrain 2026-12-11
"""

import os
import re
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from airflow import DAG  # noqa: E402
from airflow.providers.standard.operators.python import PythonOperator  # noqa: E402
from pipeline import STEPS  # noqa: E402


def _run_id(**context):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(context["run_id"]))


def _make_task(step):
    def _run(**context):
        return STEPS[step](_run_id(**context))
    _run.__name__ = step
    return _run


with DAG(
    dag_id="leukemia_retrain",
    start_date=datetime(2026, 12, 11),
    schedule=None,
    catchup=False,
    tags=["leukemia", "retrain"],
    doc_md=__doc__,
) as dag:
    tasks = {}
    for step in ["ingest", "validate", "featurize", "train", "evaluate",
                 "register"]:
        tasks[step] = PythonOperator(
            task_id=step, python_callable=_make_task(step))

    (tasks["ingest"] >> tasks["validate"] >> tasks["featurize"]
     >> tasks["train"] >> tasks["evaluate"] >> tasks["register"])
