"""Build the compact gene-space file the API needs at runtime.

The frozen champion pipeline takes the full 54,675-gene input, so the
API needs the training gene list, per-gene training medians (used as
placeholder reference values in the demo form) and the training value
range (used by the ETL scale check). Those live in the 1.4 GB data
directory, which must NOT go into the Docker image, so this script
derives them once into a small .npz next to the model artifact.

Run once:  venv/bin/python src/make_gene_space.py   (from the repo root)
Output:   models/rahi_gene_space.npz
"""

import os

import numpy as np
import pandas as pd

REPO = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(REPO, "data", "rahi")
MODELS = os.path.join(REPO, "models")
os.makedirs(MODELS, exist_ok=True)


def main():
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0)
    X = expr.T.values.astype(float)
    genes = np.array(expr.index.tolist(), dtype=str)
    medians = pd.DataFrame(X, columns=expr.index).median().values.astype(float)
    train_lo = float(np.nanmin(X))
    train_hi = float(np.nanmax(X))
    out = os.path.join(MODELS, "rahi_gene_space.npz")
    np.savez_compressed(out, genes=genes, medians=medians,
                        train_lo=train_lo, train_hi=train_hi)
    print(f"genes: {len(genes)} | medians: {len(medians)} | "
          f"range {train_lo:.0f} to {train_hi:.0f}")
    print(f"wrote {out} ({os.path.getsize(out) / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
