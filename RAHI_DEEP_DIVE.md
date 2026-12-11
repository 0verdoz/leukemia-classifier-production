# Rahi deep dive - what works, what needs improvement

Date: 2026-12-01. Data: Rahi balanced set, 258 samples (228 ALL / 30 Normal),
54,675 genes. Scripts: `src/train_rahi.py` (v1), `src/evaluate_rahi.py`
(this dive). Results: `results/rahi_v1_metrics.json`,
`results/rahi_deepdive.json`.

## Headline (v1, single split seed 42, test 52: 46 ALL / 6 Normal)

RF ROC-AUC 0.989, GB 0.975, LR 0.725, MLP 0.511. The MLP predicted ALL for
everything.

## A. Multi-seed splits (5 seeds, 80/20) - v1 was not a lucky split

- RF: ROC-AUC 0.982 ± 0.014 (range 0.958-1.000); recall ALL 0.991 ± 0.011;
  recall Normal 0.367 ± 0.125.
- GB: ROC-AUC 0.965 ± 0.022; recall ALL 0.970 ± 0.017;
  recall Normal 0.667 ± 0.105.
- LR: ROC-AUC 0.761 ± 0.048; recall ALL 0.417; recall Normal 1.000
  (over-predicts Normal).
- GB is the better-balanced model: trades a little ROC-AUC for much better
  Normal recall.

## B. Repeated 5-fold CV (3 repeats, all 258 samples)

- RF 0.974 ± 0.025; GB 0.961 ± 0.032. Consistent with A.

## C. Leave-one-GEO-out - the dataset's structural limit

- ALL 30 Normal samples come from GSE13159. Every other study has 0 normals.
- Holding out GSE13159: cannot train at all (no normals left in training).
  Holding out any other study: the test set has no normals, so ROC-AUC is
  undefined; accuracy 1.0 there only means "no ALL sample from an unseen
  study was missed".
- Consequence: LOGO cannot validate the Normal-vs-ALL boundary on this data.
  And the boundary itself is confounded with study: a model could partly be
  learning "is this from GSE13159?" instead of "is this leukaemia?".
  Section G tests exactly that.

## D. Per-subtype recall (RF, out-of-fold predictions, all 258)

- Every ALL subtype: 1.000, except B_ALL 0.933 (28/30). Normal: 0.333 (10/30).
- The model misses normals, not any leukaemia subtype.
- Overall out-of-fold: ROC-AUC 0.971, accuracy 0.915.

## E. Threshold (RF, out-of-fold probabilities)

- 0.5 is not the best cut. 0.6: accuracy 0.938, recall ALL 0.983, Normal
  0.600. 0.7: accuracy 0.946, recall ALL 0.978, Normal 0.700, F1 0.970.
- Takeaway: tune the threshold; 0.6-0.7 buys a lot of Normal recall for
  almost no ALL recall.

## F. Feature stability

- 98 of the 200 selected genes appear in all 5 seeds; 366 appear in at least
  one. The core signal is stable, the tail is not.
- Top genes by RF importance (full-data fit): 211285_s_at (0.077),
  203449_s_at (0.070), 207186_s_at (0.041), 218059_at (0.037), 200814_at
  (0.034). These are Affymetrix probe IDs - map them to gene symbols next
  for interpretability (platform annotation needed).

## G. Same-study check - GSE13159 only (90 ALL / 30 Normal)

- RF: ROC-AUC 0.987 ± 0.018; recall Normal 0.833 ± 0.105;
  recall ALL 0.978 ± 0.027.
- GB: ROC-AUC 0.987 ± 0.026; recall Normal 0.967 ± 0.067;
  recall ALL 0.967 ± 0.044.
- This is the most reassuring result in the dive: inside a single study, with
  no batch confound, the models still separate ALL from Normal at ~0.99
  ROC-AUC - and Normal recall jumps to 0.83-0.97. The signal is real, not a
  study artifact. It also suggests the full-data Normal recall is hurt by
  cross-study variation in the ALL samples.

## What works

- RF and GB separate ALL from Normal well and repeatably (ROC-AUC ~0.96-0.99
  across seeds, CV, and within one study).
- No ALL subtype is systematically missed (B_ALL slightly weakest at 0.93).
- Threshold tuning (0.6-0.7) fixes much of the Normal-recall problem at no
  real cost.
- The selected-gene core (98 genes) is stable across seeds.

## What needs improvement

- Only 30 normals, all from one study. The Normal-vs-ALL boundary is
  confounded with study, LOGO can't validate it, and a 6-normal test set
  makes Normal recall jumpy (±0.12 std). More controls from more studies is
  the single biggest improvement.
- MLP (sklearn) learned nothing (0.51) - replaced in v2 by real FNN + RNN.
- Median imputation ignores gene structure - replaced in v2 by KNN imputation.
- No SMOTE yet - added in v2 for the imbalance.
- Probe IDs not yet mapped to gene symbols - interpretability gap.
- LR is weak (0.76) - linear models struggle with 54k genes and 206 training
  samples; keep as a baseline only.
- Value range is huge (0-415,373) and the data is microarray, not RNA-seq -
  note for the TCGA comparison (different platform, different scale).

## v2 results (2026-12-01, src/train_rahi_v2.py) - DONE

Same 5 seeds as the dive, stratified 80/20, KNN imputation (k=5), SMOTE
compared on/off for every model.

- KNN imputation changed nothing measurable (RF 0.983 vs 0.982 in v1) -
  expected: only 0.04% of values were missing. Right method, not a
  performance lever here.
- SMOTE (training data only):
  - RF: ROC-AUC 0.983 → 0.982 (flat); Normal recall 0.47 → 0.60. Modest win.
  - GB: ROC-AUC 0.965 → 0.975; Normal recall 0.67 → 0.73; ALL recall
    0.97 → 0.98. Best-balanced model overall.
  - LR: 0.761 → 0.762. No change; still weak.
- Neural nets (same 5 seeds):
  - FNN: ROC-AUC 0.805 (class weights) / 0.776 (SMOTE); recall ALL 0.37,
    Normal 1.00 - over-predicts Normal, the mirror image of the MLP's failure.
  - RNN: ROC-AUC 0.741 (class weights) / 0.759 (SMOTE); the class-weight
    version is the most balanced net (ALL 0.61 / Normal 0.60).
  - Verdict: much better than the MLP's 0.51, but far behind the trees
    (0.98). 206 training samples is too little for these nets to compete;
    they need more data or fewer features. The TCGA set (220 samples) won't
    fix the data-size problem either.
- Rahi champion: GB + SMOTE (ROC-AUC 0.975, ALL recall 0.98, Normal recall
  0.73), with RF + SMOTE close behind (0.982 / 0.99 / 0.60).
