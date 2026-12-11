"""Dataset validation for the Rahi leukaemia retraining pipeline (Day 3).

A training dataset must be checked BEFORE it is allowed near the model:
a file on the wrong scale, with the wrong genes, or with mismatched
labels would silently corrupt the retrained champion. The checks here
reuse the ETL's own rules from src/etl.py (gene alignment and the
scale flag) and add the checks the ETL does not do on uploads:
row count, gene count, label set, value range, and non-numeric share.

For training data every check is a hard failure, not a warning: the
ETL only warns about scale on uploads because a human is there to
decide; the pipeline runs unattended, so a suspect file must stop
the run instead of producing a bad model.

Usage:
    from validate import validate_dataset, DatasetValidationError
    report = validate_dataset(expr_path, meta_path, all_genes,
                              model_genes, medians, training_range)
    # raises DatasetValidationError listing every failed check.
"""

import os

import numpy as np
import pandas as pd

from etl import align_to_model, load_table

KNOWN_SUBTYPES = {
    "ALL_TEL_AML1", "ALL_Hyperdiploid", "B_ALL", "T_ALL", "Normal",
    "ALL_E2A_PBX1", "ALL_other", "ALL_MLL_rearranged", "ALL_Ph_positive",
}
EXPECTED_SAMPLES = 258
EXPECTED_GENES = 54675
MAX_NON_NUMERIC_FRACTION = 0.01


class DatasetValidationError(ValueError):
    """Raised with every failed check listed, so nothing is hidden."""


def validate_dataset(expr_path, meta_path, all_genes, model_genes,
                     medians, training_range,
                     expected_samples=EXPECTED_SAMPLES,
                     expected_genes=EXPECTED_GENES):
    """Validate one expression + metadata file pair. Returns a report
    dict on success; raises DatasetValidationError on any failure."""
    failures = []
    report = {"expression_file": os.path.basename(expr_path),
              "metadata_file": os.path.basename(meta_path)}

    # --- 1. expression file parses as a table -------------------------
    try:
        expr = load_table(expr_path)  # genes (index) x samples (columns)
    except ValueError as exc:
        raise DatasetValidationError(
            f"expression file unreadable: {exc}") from exc
    report["genes_in_file"] = int(len(expr.index))
    report["samples_in_file"] = int(len(expr.columns))

    # --- 2. row count: samples -----------------------------------------
    if len(expr.columns) != expected_samples:
        failures.append(
            f"sample count {len(expr.columns)} != expected "
            f"{expected_samples}")
    # --- 3. gene count --------------------------------------------------
    if len(expr.index) != expected_genes:
        failures.append(
            f"gene count {len(expr.index)} != expected {expected_genes}")

    # --- 4. metadata parses and matches the expression samples ---------
    try:
        meta = pd.read_csv(meta_path)
    except Exception as exc:  # noqa: BLE001 - report any parse failure
        raise DatasetValidationError(
            f"metadata file unreadable: {exc}") from exc
    if "sample_id" not in meta.columns or "subtype" not in meta.columns:
        failures.append("metadata must have sample_id and subtype columns")
        meta_ids, subtypes = set(), []
    else:
        meta_ids = set(str(s).strip() for s in meta["sample_id"])
        subtypes = list(meta["subtype"])
    expr_ids = set(str(c).strip() for c in expr.columns)
    if meta_ids and meta_ids != expr_ids:
        only_meta = sorted(meta_ids - expr_ids)[:5]
        only_expr = sorted(expr_ids - meta_ids)[:5]
        failures.append(
            f"metadata sample IDs do not match expression samples "
            f"(only in metadata: {only_meta}, only in expression: "
            f"{only_expr})")
    report["metadata_rows"] = int(len(meta))

    # --- 5. label set ----------------------------------------------------
    unknown = sorted(set(str(s) for s in subtypes) - KNOWN_SUBTYPES)
    if unknown:
        failures.append(f"unknown subtypes in metadata: {unknown}")
    n_normal = int(sum(1 for s in subtypes if s == "Normal"))
    n_all = int(sum(1 for s in subtypes if s != "Normal"))
    report["n_all"] = n_all
    report["n_normal"] = n_normal
    if n_normal == 0 or n_all == 0:
        failures.append("need both ALL and Normal samples to train")

    # --- 6. gene alignment + scale flag (the ETL's own checks) ----------
    # align_to_model wants samples x genes; the training file is genes
    # x samples, so transpose first.
    df = expr.T
    df.index = [str(i).strip() for i in df.index]
    df.columns = [str(c).strip() for c in df.columns]
    try:
        _aligned, etl_report = align_to_model(
            df, list(all_genes), list(model_genes), medians, training_range)
    except Exception as exc:  # noqa: BLE001 - alignment must not crash validation
        failures.append(f"gene alignment failed: {exc}")
        etl_report = {}
    report["genes_matched"] = etl_report.get("genes_matched")
    report["genes_missing"] = etl_report.get("genes_missing_left_for_imputer")
    if etl_report.get("genes_matched") is not None and \
            etl_report["genes_matched"] != expected_genes:
        failures.append(
            f"only {etl_report['genes_matched']} of {expected_genes} "
            f"training genes matched the file")
    scale_warning = etl_report.get("scale_warning")
    report["scale_warning"] = scale_warning
    if scale_warning:
        # For training data a scale problem is a failure, not a warning:
        # log2 or negative values would corrupt the retrained model.
        failures.append(f"scale problem: {scale_warning}")

    # --- 7. value range --------------------------------------------------
    values = expr.values.astype(float)
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    report["value_range"] = (round(lo, 2), round(hi, 2))
    train_lo, train_hi = training_range
    if lo < 0:
        failures.append(
            f"negative expression values (min {lo:.2f}); training range "
            f"is {train_lo:.0f} to {train_hi:.0f}")
    if hi > train_hi:
        failures.append(
            f"max value {hi:.2f} exceeds training max {train_hi:.0f} - "
            f"different scale or protocol, do not train on this")

    # --- 8. non-numeric share ---------------------------------------------
    non_numeric = int(np.isnan(values).sum())
    total = int(values.size)
    frac = non_numeric / total if total else 1.0
    report["non_numeric_cells"] = non_numeric
    report["non_numeric_fraction"] = round(frac, 6)
    if frac > MAX_NON_NUMERIC_FRACTION:
        failures.append(
            f"non-numeric / empty cells are {frac:.1%} of the table "
            f"(limit {MAX_NON_NUMERIC_FRACTION:.0%}) - file looks corrupt")

    if failures:
        report["failures"] = failures
        raise DatasetValidationError(
            "dataset validation failed:\n- " + "\n- ".join(failures))
    report["status"] = "passed"
    return report
