"""ETL: take an uploaded expression dataset and make it fit the model.

The user asked for a pipeline that uploads a dataset, transforms it to fit
what the model needs, and loads it into the model. That is exactly what this
does - three steps, each reported so nothing happens silently:

1. Extract - read a CSV / TSV / gzipped table. First column is the sample
   ID (or the row index, if the first column is numeric).
2. Transform - align the columns to the model's full input space
   (54,675 training genes):
   - columns that match a training gene (exact probe ID, whitespace
     stripped) are kept;
   - genes missing from the upload are left as NaN, and the pipeline's
     KNN imputer fills them from the most similar training samples
     (reported, not hidden). Median-filling was tried first and dropped:
     the training medians are ALL-dominated (88% of samples), so a
     median-filled row looks like ALL on 185 of the 200 selected genes
     and the model calls almost everything ALL;
   - extra columns the training data never had are dropped (counted).
   A scale check compares the upload's value range with the training
   data's. The Rahi model was trained on raw microarray intensities
   (0-415,373). If an upload's values look log2-transformed or otherwise
   rescaled, the report flags it - the ETL does NOT silently convert
   scales, because a wrong guess there would corrupt every prediction.
3. Load - return the aligned frame (samples x 200 model genes, in model
   order) plus a plain-language report, ready for the pipeline's transform
   and the model.

Usage:
    df = load_table(uploaded_file)
    aligned, report = align_to_model(df, MODEL_GENES, TRAINING_MEDIANS,
                                     TRAINING_RANGE)
"""

import numpy as np
import pandas as pd


def load_table(file):
    """Read an uploaded expression table into a samples x genes DataFrame.

    Accepts CSV or TSV, plain or gzipped. The first column is treated as the
    sample ID when it holds non-numeric labels; otherwise the row index is
    used and all columns are genes.
    """
    try:
        df = pd.read_csv(file, sep=None, engine="python", index_col=0)
    except Exception as exc:  # noqa: BLE001 - report any parse failure plainly
        raise ValueError(f"could not read the file as a table: {exc}") from exc
    if df.empty:
        raise ValueError("the file has no data rows.")
    df.columns = [str(c).strip() for c in df.columns]
    df.index = [str(i).strip() for i in df.index]
    # Coerce everything to numeric; anything that will not parse becomes NaN
    # and is counted in the report.
    numeric = df.apply(pd.to_numeric, errors="coerce")
    return numeric


def align_to_model(df, all_genes, model_genes, training_medians, training_range):
    """Align an uploaded table to the model's full input space.

    The pipeline was fitted on all training genes (54,675 probes) and does
    its own selection down to 200 inside, so the aligned frame must carry
    every training gene - not just the 200. Genes missing from the upload
    are filled with their training median; columns the training data never
    had are dropped.

    Returns (aligned_df, report). aligned_df has one row per sample and
    every training gene as a column, in training order.
    """
    all_genes = list(all_genes)
    model_genes = list(model_genes)
    # NOTE: build this set ONCE. Writing `c not in set(all_genes)` inside
    # the comprehension below rebuilds the 54,675-element set for every
    # column and costs ~150 s; hoisted it costs nothing.
    all_genes_set = set(all_genes)
    present_model = [g for g in model_genes if g in df.columns]
    missing_model = [g for g in model_genes if g not in df.columns]
    extra = [c for c in df.columns if c not in all_genes_set]
    non_numeric = int(df.isna().sum().sum())

    # One vectorised reindex, NOT a per-gene loop: assigning 54,675
    # columns one at a time fragments the frame (pandas
    # PerformanceWarning) and takes ~25+ min per upload, which made the
    # smoke test unable to finish. reindex does the identical thing in
    # one pass: present genes keep their values, missing genes become
    # NaN for the pipeline's KNN imputer, extras are dropped, order
    # follows all_genes. Verified equivalent to the loop on a synthetic
    # case (pd.testing.assert_frame_equal).
    aligned = df.reindex(columns=all_genes).astype(float)
    # Stray NaNs inside present columns are likewise left for the KNN
    # imputer - the pipeline was built for exactly this.
    lo, hi = float(np.nanmin(df.values)), float(np.nanmax(df.values))
    train_lo, train_hi = training_range
    scale_warning = None
    if hi < 100:
        scale_warning = (
            f"values run {lo:.2f} to {hi:.2f} - that looks log2-transformed "
            f"or rescaled. The model was trained on raw intensities "
            f"({train_lo:.0f} to {train_hi:.0f}), so these predictions may "
            f"not be comparable. Upload raw intensities if you have them."
        )
    elif lo < 0:
        scale_warning = (
            f"values include negatives (min {lo:.2f}). The model was trained "
            f"on raw intensities ({train_lo:.0f} to {train_hi:.0f}), so "
            f"negative values are unexpected - check the file."
        )
    report = {
        "samples": int(len(df)),
        "genes_in_file": int(len(df.columns)),
        "genes_matched": len([g for g in all_genes if g in df.columns]),
        "genes_matched_model": len(present_model),
        "genes_missing_filled_with_median": 0,
        "genes_missing_left_for_imputer": len(missing_model),
        "genes_dropped_not_used_by_model": len(extra),
        "non_numeric_or_empty_cells": non_numeric,
        "value_range": (round(lo, 2), round(hi, 2)),
        "missing_genes": missing_model[:20],
        "scale_warning": scale_warning,
    }
    return aligned, report
