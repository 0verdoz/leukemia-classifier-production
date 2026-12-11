"""Prove the dataset validation actually catches bad inputs (Day 3).

Builds small bad files in /tmp and checks each one fails validation
with the right check named - and that the real dataset passes.
Run:  venv/bin/python src/test_validation.py   (from the repo root)

Each case asserts its target failure appears in the error; a case may
trip other checks too (e.g. a 10-sample file also fails the row
count), which is fine - the point is the named check fires.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from validate import DatasetValidationError, validate_dataset  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(REPO, "data", "rahi")
MODELS = os.path.join(REPO, "models")
RESULTS = os.path.join(REPO, "results")
TMP = "/tmp/valtest"
os.makedirs(TMP, exist_ok=True)

CASES = []


def case(name):
    def deco(fn):
        CASES.append((name, fn))
        return fn
    return deco


def _gene_space():
    space = np.load(os.path.join(MODELS, "rahi_gene_space.npz"))
    all_genes = [str(g) for g in space["genes"]]
    medians = pd.Series(space["medians"], index=all_genes)
    train_range = (float(space["train_lo"]), float(space["train_hi"]))
    with open(os.path.join(RESULTS, "rahi_adaboost_smote_v3.json")) as f:
        meta = json.load(f)
    # Order matches validate_dataset(expr, meta, all_genes, model_genes,
    # medians, training_range).
    return all_genes, meta["selected_genes"], medians, train_range


def _expect_fail(name, expr_path, meta_path, ctx, needle):
    try:
        validate_dataset(expr_path, meta_path, *ctx)
    except DatasetValidationError as exc:
        assert needle in str(exc), (
            f"{name}: failed, but without '{needle}':\n{exc}")
        print(f"PASS {name}: failed as expected ('{needle}')")
        return
    raise AssertionError(f"{name}: PASSED validation but should have failed")


@case("real dataset passes")
def t_good(ctx):
    report = validate_dataset(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"), *ctx)
    assert report["status"] == "passed"
    print(f"PASS real dataset passes: {report['samples_in_file']} samples, "
          f"{report['genes_matched']} genes matched")


@case("wrong gene count (100 genes)")
def t_gene_count(ctx):
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0, nrows=100)
    p = os.path.join(TMP, "expr_100genes.csv")
    expr.to_csv(p)
    _expect_fail("wrong gene count (100 genes)", p,
                 os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"),
                 ctx, "gene count")


@case("log2-scale values")
def t_log2(ctx):
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0, nrows=2000)
    log2 = np.log2(expr.values.astype(float) + 1)
    pd.DataFrame(log2, index=expr.index, columns=expr.columns).to_csv(
        os.path.join(TMP, "expr_log2.csv"))
    meta = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"), nrows=10)
    meta.to_csv(os.path.join(TMP, "meta_10.csv"), index=False)
    _expect_fail("log2-scale values", os.path.join(TMP, "expr_log2.csv"),
                 os.path.join(TMP, "meta_10.csv"), ctx, "scale problem")


@case("negative values")
def t_negative(ctx):
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0, nrows=2000)
    neg = expr.values.astype(float) - 5000
    pd.DataFrame(neg, index=expr.index, columns=expr.columns).to_csv(
        os.path.join(TMP, "expr_negative.csv"))
    meta = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"), nrows=10)
    meta.to_csv(os.path.join(TMP, "meta_10.csv"), index=False)
    _expect_fail("negative values", os.path.join(TMP, "expr_negative.csv"),
                 os.path.join(TMP, "meta_10.csv"), ctx, "negative")


@case("empty file")
def t_empty(ctx):
    p = os.path.join(TMP, "expr_empty.csv")
    open(p, "w").close()
    try:
        validate_dataset(p, os.path.join(
            DATA, "FINAL_balanced_all_metadata_V2.csv"), *ctx)
    except (DatasetValidationError, ValueError) as exc:
        print(f"PASS empty file: failed as expected ({str(exc)[:80]})")
        return
    raise AssertionError("empty file: PASSED validation but should fail")


@case("metadata sample IDs do not match")
def t_meta_mismatch(ctx):
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0, nrows=100)
    expr.to_csv(os.path.join(TMP, "expr_100genes.csv"))
    meta = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"))
    meta["sample_id"] = ["WRONG_" + str(s) for s in meta["sample_id"]]
    meta.to_csv(os.path.join(TMP, "meta_wrong.csv"), index=False)
    _expect_fail("metadata sample IDs do not match",
                 os.path.join(TMP, "expr_100genes.csv"),
                 os.path.join(TMP, "meta_wrong.csv"), ctx, "do not match")


@case("mostly non-numeric cells")
def t_nonnumeric(ctx):
    expr = pd.read_csv(
        os.path.join(DATA, "FINAL_balanced_all_expression_V2.csv"),
        index_col=0, nrows=100)
    arr = expr.values.astype(object)
    arr[:, ::2] = "abc"  # half the cells are text
    pd.DataFrame(arr, index=expr.index, columns=expr.columns).to_csv(
        os.path.join(TMP, "expr_text.csv"))
    _expect_fail("mostly non-numeric cells",
                 os.path.join(TMP, "expr_text.csv"),
                 os.path.join(DATA, "FINAL_balanced_all_metadata_V2.csv"),
                 ctx, "non-numeric")


def main():
    ctx = _gene_space()
    for name, fn in CASES:
        fn(ctx)
    print(f"\nALL {len(CASES)} VALIDATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
