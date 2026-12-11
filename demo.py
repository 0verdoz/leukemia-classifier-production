"""Demo script for the productionized leukaemia classifier.

Shows the full Day 1-5 story in one run: frozen champion served by
FastAPI, Postgres prediction + drift logging, and the extractive RAG
explanation agent with citations.

Prerequisites: the Rahi data downloaded (src/download_rahi.py) and
the API running:

    DATABASE_URL=postgresql://leukemia:leukemia@127.0.0.1:5432/leukemia \\
        venv/bin/python src/api.py

Then:  venv/bin/python demo.py

Or with Docker (on a machine where containers can start):

    docker compose up --build
    venv/bin/python demo.py

No LLM, no API key. Everything here runs locally.
"""

import io
import json
import os
import urllib.request

import pandas as pd

BASE = "http://127.0.0.1:8000"
ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data", "rahi")
EXPR_FILE = "FINAL_balanced_all_expression_V2.csv"
META_FILE = "FINAL_balanced_all_metadata_V2.csv"


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.load(r)


def post_json(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def post_upload(df, explain=True):
    buf = io.BytesIO()
    df.to_csv(buf)
    body = (b"--BOUNDARY\r\n"
            b'Content-Disposition: form-data; name="file"; '
            b'filename="demo.csv"\r\n'
            b"Content-Type: text/csv\r\n\r\n" + buf.getvalue()
            + b"\r\n--BOUNDARY--\r\n")
    req = urllib.request.Request(
        BASE + f"/api/predict/upload?explain={'true' if explain else 'false'}",
        data=body,
        headers={"Content-Type": "multipart/form-data; boundary=BOUNDARY"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def show_explanation(expl):
    print(f"  explanation (retrieval: {expl['retrieval_method']}):")
    for st in expl["statements"]:
        print(f"    - {st['text']}")
        print(f"      cites: {', '.join(st['citations'])}")
    d = expl["drift"]
    print(f"  drift: {d['status']}"
          + (f" ({d['n_genes_checked']} genes checked, "
             f"fraction outside {d['fraction_outside']}, "
             f"threshold {d['threshold']})"
             if d["status"] in ("ok", "out_of_distribution") else ""))


def main():
    try:
        health = get("/health")
    except Exception as exc:  # noqa: BLE001 - tell the user how to start it
        print(f"API is not running on {BASE} ({exc}).")
        print("Start it first:")
        print("  DATABASE_URL=postgresql://leukemia:leukemia@"
              "127.0.0.1:5432/leukemia venv/bin/python src/api.py")
        raise SystemExit(1)
    print(f"health: {health['model']} | threshold {health['threshold']} | "
          f"db {health['db']} | drift {health['drift']}")

    expr = pd.read_csv(os.path.join(DATA, EXPR_FILE), index_col=0)
    meta = pd.read_csv(os.path.join(DATA, META_FILE)).set_index("sample_id")
    top15 = json.load(open(os.path.join(
        ROOT, "results", "rahi_adaboost_smote_v3.json")))["top_15_genes"]
    all_sid = meta[meta["subtype"] != "Normal"].index[0]
    normal_sid = meta[meta["subtype"] == "Normal"].index[0]

    for sid, label in ((all_sid, "ALL"), (normal_sid, "Normal")):
        genes = {t["gene"]: float(expr.at[t["gene"], sid]) for t in top15}
        out = post_json("/api/predict", {
            "genes": genes, "sample_id": sid, "explain": True})
        res = out["results"][0]
        print(f"\nmanual {label} sample {sid}: P(ALL)={res['p_all']} "
              f"call={res['call']} drift={res['drift']['status']}")
        show_explanation(out["explanation"])

    # 3-sample upload: 2 ALL + 1 Normal, with cited explanations.
    cols = [all_sid,
            meta[meta["subtype"] != "Normal"].index[1],
            normal_sid]
    out = post_upload(expr[cols].T)
    print("\nupload (2 ALL + 1 Normal):")
    for res, expl in zip(out["results"], out["explanations"]):
        print(f"  {res['sample']}: P(ALL)={res['p_all']} call={res['call']} "
              f"drift={res['drift']['status']}")

    # Drift demo: the same ALL sample with every value x0.1, as a
    # full-gene upload (a 15-gene manual form cannot be drift-checked,
    # so the shift has to come through an upload). GSM330047 is the
    # lowest-scale training sample, so collapsing it x0.1 pushes every
    # gene below the training range. The model still predicts, but
    # the drift check flags it out-of-distribution.
    shifted = expr[[all_sid]].T.copy()
    shifted.index = [f"{all_sid}-x0.1"]
    shifted = shifted * 0.1
    out = post_upload(shifted)
    res = out["results"][0]
    print(f"\nshifted sample {all_sid}-x0.1: P(ALL)={res['p_all']} "
          f"call={res['call']} drift={res['drift']['status']} "
          f"(fraction {res['drift'].get('fraction_outside')}, "
          f"threshold {res['drift'].get('threshold')})")
    print("  (drift flags it even though the model still calls it: "
          "the input is further from training than ~95% of real samples)")

    recent = get("/api/predictions?limit=5")
    print(f"\nrecent predictions logged to Postgres: "
          f"{len(recent['predictions'])} shown")
    for row in recent["predictions"]:
        print(f"  {row['sample_id']}: P(ALL)={row['p_all']:.4f} "
              f"call={row['call']} ({row['source']}, "
              f"{row['created_at']})")
    print("\nDemo done. Every prediction above is in the Postgres "
          "predictions table; every drift check is in drift_checks.")


if __name__ == "__main__":
    main()
