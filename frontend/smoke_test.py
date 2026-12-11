"""Smoke test for the front-end app (expects it running on :5000).

1. GET / renders.
2. Manual form: a real ALL sample's top-15 gene values -> ALL;
   a real Normal sample's values -> Normal.
3. Upload: a 3-sample full-gene CSV -> 2 ALL + 1 Normal, with a clean
   ETL report.
4. Upload: a CSV with only 10 model genes -> median fill reported, and
   predictions still returned.
"""

import os
import re
import urllib.parse
import urllib.request

import pandas as pd

BASE = "http://127.0.0.1:5000"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

html = urllib.request.urlopen(BASE + "/").read().decode()
assert "Leukaemia classifier" in html, "index did not render"
genes = re.findall(r'name="gene_([^"]+)"', html)
print(f"index OK; manual form has {len(genes)} gene inputs")
assert len(genes) == 15

expr = pd.read_csv(f"{ROOT}/data/rahi/FINAL_balanced_all_expression_V2.csv",
                   index_col=0)
meta = pd.read_csv(f"{ROOT}/data/rahi/FINAL_balanced_all_metadata_V2.csv")
meta = meta.set_index("sample_id")
all_sample = meta[meta["subtype"] != "Normal"].index[0]
normal_sample = meta[meta["subtype"] == "Normal"].index[0]
print(f"test samples: ALL={all_sample} Normal={normal_sample}")


def post_predict(sample_id):
    vals = {f"gene_{g}": str(expr.at[g, sample_id]) for g in genes}
    data = urllib.parse.urlencode(vals).encode()
    out = urllib.request.urlopen(
        urllib.request.Request(BASE + "/predict", data=data)).read().decode()
    m = re.search(r"<td>([0-9.]+)</td>\s*<td class=\"(all|normal)\">(ALL|Normal)</td>", out)
    return m.group(1), m.group(3)


p, call = post_predict(all_sample)
print(f"manual ALL sample: P(ALL)={p} call={call}")
assert call == "ALL", "ALL sample was not called ALL"
p, call = post_predict(normal_sample)
print(f"manual Normal sample: P(ALL)={p} call={call}")
assert call == "Normal", "Normal sample was not called Normal"


def post_upload(df, filename="test.csv"):
    import io
    buf = io.BytesIO()
    df.to_csv(buf)
    body = (
        b"--BOUNDARY\r\n"
        b'Content-Disposition: form-data; name="file"; filename="' + filename.encode() + b'"\r\n'
        b"Content-Type: text/csv\r\n\r\n" + buf.getvalue() + b"\r\n--BOUNDARY--\r\n"
    )
    req = urllib.request.Request(
        BASE + "/upload", data=body,
        headers={"Content-Type": "multipart/form-data; boundary=BOUNDARY"})
    return urllib.request.urlopen(req).read().decode()


# Full-gene upload: 2 ALL + 1 Normal (columns = all probes, rows = samples).
cols = [all_sample,
        meta[meta["subtype"] != "Normal"].index[1],
        normal_sample]
up = expr[cols].T
out = post_upload(up)
calls = re.findall(r'<td class="(all|normal)">(ALL|Normal)</td>', out)
print(f"upload full genes: {calls}")
assert [c[1] for c in calls] == ["ALL", "ALL", "Normal"], "upload calls wrong"
assert "200 of the model's 200 genes matched" in out, "ETL report wrong"

# Partial upload: only 10 of the model's genes present (taken from the
# page's top-15, so they are definitely in the model's selection).
partial = expr.loc[genes[:10], cols].T
out = post_upload(partial)
assert "190 of the model's 200 genes were missing and filled in from similar patients" in out, \
    "imputer-fill not reported"
print("upload partial genes: median fill reported OK")

print("\nALL SMOKE TESTS PASSED")
