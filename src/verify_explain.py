"""End-to-end verification for the Day 4 explanation agent.

Starts the FastAPI service on :8001 (no Postgres: DATABASE_URL is
unset, so prediction logging is off) and checks:

1. /api/explain on a known ALL sample (GSM330047): call ALL, 5
   statements, every statement cited, every citation resolves to a
   corpus passage, every gene named is in the corpus.
2. Same on a known Normal sample (GSM331462): call Normal.
3. /api/predict/upload?explain=true on a 3-sample file: 3 calls
   (ALL, ALL, Normal) and 3 explanations.
4. The validator catches a tampered explanation: an invented gene
   (BRCA1) and a statement with no citation must both be flagged.
5. The HTML demo renders an explanation when the checkbox is set.

Usage: venv/bin/python src/verify_explain.py
Exit code 0 = all checks passed.
"""

import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "http://127.0.0.1:8001"
FAILURES = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return r.read().decode()


def post_json(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def post_multipart(path, df, filename="test.csv"):
    buf = io.BytesIO()
    df.to_csv(buf)
    body = (b"--BOUNDARY\r\n"
            b'Content-Disposition: form-data; name="file"; filename="'
            + filename.encode() + b'"\r\n'
            b"Content-Type: text/csv\r\n\r\n" + buf.getvalue()
            + b"\r\n--BOUNDARY--\r\n")
    req = urllib.request.Request(
        BASE + path, data=body,
        headers={"Content-Type": "multipart/form-data; boundary=BOUNDARY"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode()


def main():
    corpus = json.load(open(f"{ROOT}/corpus/explain_corpus.json"))
    by_id = {p["id"] for p in corpus["passages"]}
    gene_passages = [p for p in corpus["passages"] if p["kind"] == "gene"]
    allowed_probes = {p["probe"] for p in gene_passages}
    allowed_symbols = {p["symbol"] for p in gene_passages}

    expr = pd.read_csv(f"{ROOT}/data/rahi/FINAL_balanced_all_expression_V2.csv",
                       index_col=0)
    meta = pd.read_csv(f"{ROOT}/data/rahi/FINAL_balanced_all_metadata_V2.csv")
    meta = meta.set_index("sample_id")
    all_sample = meta[meta["subtype"] != "Normal"].index[0]
    normal_sample = meta[meta["subtype"] == "Normal"].index[0]
    print(f"test samples: ALL={all_sample} Normal={normal_sample}")

    proc = subprocess.Popen(
        [f"{ROOT}/venv/bin/python", "-m", "uvicorn", "src.api:app",
         "--port", "8001"],
        cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                get("/health")
                break
            except Exception:
                time.sleep(2)
        else:
            check("service starts", False)
            return 1
        check("service starts", True)

        def audit_explanation(ex, label):
            """Every statement cited, citations resolve, genes in corpus."""
            ok = True
            if ex is None:
                check(f"{label}: explanation present", False)
                return False
            stmts = ex.get("statements", [])
            check(f"{label}: 5 statements", len(stmts) == 5,
                  f"(got {len(stmts)})")
            ok = ok and len(stmts) == 5
            for i, st in enumerate(stmts):
                cites = st.get("citations", [])
                if not cites:
                    check(f"{label}: statement {i} cited", False)
                    ok = False
                for c in cites:
                    if c not in by_id:
                        check(f"{label}: citation {c} resolves", False)
                        ok = False
                for probe in re.findall(r"\b\d+_[asx]_at\b|\b\d+_g_at\b",
                                        st["text"]):
                    if probe not in allowed_probes:
                        check(f"{label}: probe {probe} in corpus", False)
                        ok = False
                for word in re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", st["text"]):
                    if word in ("ALL",):
                        continue
                    if word not in allowed_symbols and word not in (
                            ex["sample_id"],):
                        check(f"{label}: symbol {word} in corpus", False)
                        ok = False
            check(f"{label}: all statements cited, genes in corpus", ok)
            check(f"{label}: drift hook present, not_checked",
                  ex.get("drift", {}).get("status") == "not_checked")
            return ok

        # 1. ALL sample
        top = [t["gene"] for t in json.load(
            open(f"{ROOT}/results/rahi_adaboost_smote_v3.json"))["top_15_genes"]]
        genes = {g: float(expr.at[g, all_sample]) for g in top}
        out = post_json("/api/explain",
                        {"genes": genes, "sample_id": all_sample})
        check("ALL sample called ALL",
              out["results"][0]["call"] == "ALL",
              f"(P={out['results'][0]['p_all']})")
        audit_explanation(out.get("explanation"), "ALL explanation")
        print("  ALL explanation method:",
              out["explanation"]["retrieval_method"],
              "| fallback used:",
              out["explanation"]["retrieval_fallback_used"])

        # 2. Normal sample
        genes = {g: float(expr.at[g, normal_sample]) for g in top}
        out = post_json("/api/explain",
                        {"genes": genes, "sample_id": normal_sample})
        check("Normal sample called Normal",
              out["results"][0]["call"] == "Normal",
              f"(P={out['results'][0]['p_all']})")
        audit_explanation(out.get("explanation"), "Normal explanation")

        # 3. upload with explanations
        cols = [all_sample,
                meta[meta["subtype"] != "Normal"].index[1], normal_sample]
        up = expr[cols].T
        # multipart upload needs a raw POST, not JSON
        buf = io.BytesIO()
        up.to_csv(buf)
        body = (b"--BOUNDARY\r\n"
                b'Content-Disposition: form-data; name="file"; filename="t.csv"\r\n'
                b"Content-Type: text/csv\r\n\r\n" + buf.getvalue()
                + b"\r\n--BOUNDARY--\r\n")
        req = urllib.request.Request(
            BASE + "/api/predict/upload?explain=true", data=body,
            headers={"Content-Type": "multipart/form-data; boundary=BOUNDARY"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out = json.load(r)
        calls = [x["call"] for x in out["results"]]
        check("upload calls ALL, ALL, Normal", calls == ["ALL", "ALL", "Normal"],
              f"(got {calls})")
        exs = out.get("explanations", [])
        check("upload returns 3 explanations", len(exs) == 3,
              f"(got {len(exs)})")
        for i, ex in enumerate(exs):
            audit_explanation(ex, f"upload explanation {i}")

        # 4. validator catches tampering
        from explain import validate_explanation
        bad = {"sample_id": "X", "statements": [
            {"text": "BRCA1 drives this call.", "citations": ["gene:214812_s_at"]},
            {"text": "No citation here.", "citations": []},
        ]}
        by_id_map = {p["id"]: p for p in corpus["passages"]}
        viols = validate_explanation(bad, by_id_map, allowed_probes,
                                     allowed_symbols)
        check("validator flags invented gene BRCA1",
              any("BRCA1" in v for v in viols), f"({viols})")
        check("validator flags uncited statement",
              any("no citation" in v for v in viols), f"({viols})")

        # 5. HTML demo with the checkbox
        data = urllib.parse.urlencode(
            {f"gene_{g}": str(expr.at[g, all_sample]) for g in top}
            | {"explain": "1"}).encode()
        req = urllib.request.Request(BASE + "/predict", data=data)
        html = urllib.request.urlopen(req, timeout=300).read().decode()
        check("HTML demo shows explanation section",
              "Why the model called it that" in html)
        check("HTML demo shows a citation",
              "[gene:" in html or "[model:" in html)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()

    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("ALL EXPLAIN CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
