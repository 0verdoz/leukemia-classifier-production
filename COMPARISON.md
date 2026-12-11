# Rahi vs TCGA+GTEx - comparison

Two classifiers for the same kind of task (leukaemia vs normal blood),
built with the same pipeline (KNN impute → variance filter → SelectKBest
200 → scaler; RF / GB / LR × SMOTE; FNN / RNN × SMOTE / class weights;
5 seeds, stratified 80/20). Same code, different data - so the difference
in results is the data, not the method.

## Headline

- **Rahi is the classifier you can trust.** Its numbers are lower
  (ROC-AUC ~0.98) but the signal survived a same-study check: it is real
  leukaemia biology.
- **TCGA+GTEx looks perfect (ROC-AUC 1.0000) and is not.** The batch test
  proves the Gradient Boosting champion learned to tell TCGA from GTEx,
  not AML from normal blood. It called 92% of breast tumours
  "leukaemia" - because they came from TCGA. It must not ship as a
  leukaemia predictor. (Nuance: Random Forest and logistic regression
  called 0% of the breast tumours leukaemia - the batch failure is
  model-specific, not universal. See the TCGA cons below.)

## Side by side

| | Rahi (ALL) | TCGA+GTEx (AML) |
|---|---|---|
| Samples | 258 (228 ALL / 30 Normal) | 243 (173 LAML / 70 GTEx blood) |
| Platform | Microarray (Affymetrix) | RNA-seq, log2(TPM+0.001), Toil recompute |
| Features | 54,675 probes | 60,498 Ensembl genes |
| Missing values | 5,400 (0.04%) | 0 |
| Imbalance | 88/12 | 71/29 |
| Best tree | AdaBoost+SMOTE ROC-AUC 0.9834, ALL recall 0.987, Normal recall 0.80 (v3 champion; GB+SMOTE was 0.975/0.98/0.73 in v2) | Every model ROC-AUC 1.0000, recalls 1.0/1.0 |
| Best net | FNN 0.78-0.81, RNN 0.74-0.76 | FNN/RNN 1.0000 |
| Feature stability | 98/200 genes in all 5 seeds | 143/200 genes in all 5 seeds |
| Top genes | Affymetrix probe IDs (not yet mapped to symbols) | Pseudogenes: RN7SL182P, SETP10, HNRNPA1P5, RPS3AP28, RPL31P19, ... |
| Batch check | Same-study (GSE13159 only): RF 0.987, GB 0.987, Normal recall 0.83/0.97 - signal is REAL | Cross-tissue: 92% of TCGA breast tumours called LAML, 0% of GTEx muscle - PROJECT DETECTOR |

## Rahi - pros and cons

Pros:
- The signal is real. The same-study check (train and test inside
  GSE13159, the one study that has both ALL and Normal samples) still
  scores 0.987 - the boundary is leukaemia, not study.
- Subtype detail: 8 ALL subtypes, per-subtype recall 1.0 except B_ALL
  0.93. A model that knows subtypes is more useful than a yes/no box.
- Honest numbers: 0.9834 with a known weak spot (Normal recall 0.80) is a
  result you can stand behind.
- Balanced design per subtype (18-40 samples each).

Cons:
- Small: 258 samples, and only 30 normals - the Normal side of the
  boundary is thin (test sets have 6 normals).
- Imbalanced 88/12; Normal recall is fragile.
- All 30 normals come from one GEO study (GSE13159), so the boundary is
  still partly confounded with study - the same-study check reassures,
  but it cannot fully remove the doubt.
- Microarray, not RNA-seq; single-author Zenodo dataset, not a journal
  paper.
- Nets are weak here (FNN 0.78-0.81, RNN 0.74-0.76): 206 training
  samples is too little for them.

## TCGA+GTEx - pros and cons

Pros:
- Better data on paper: RNA-seq (current tech), 60,498 genes, zero
  missing values, more cases (173), milder imbalance (71/29).
- Same-pipeline Toil recompute - TCGA and GTEx processed identically,
  which is the standard defence against batch effects. It was not enough.
- The failure is itself useful: it is a clean, measured demonstration
  of the batch trap the Frontiers paper warned about.

Cons:
- The 1.0000 is an artefact for the Gradient Boosting champion. It
  detects the project, not the disease: 92% of TCGA breast tumours
  called "LAML", 0% of GTEx muscle. Any TCGA sample fed to it would
  likely come back "leukaemia".
- The batch failure is model-specific, not universal: Random Forest
  and logistic regression call 0 of 50 breast tumours LAML, confidently
  (mean probability 0.09 and 0.01). That does not clear them - the
  reverse confound (GTEx with leukaemia, TCGA normal blood) does not
  exist in the data, so no test can prove they learned real biology.
  The verdict stands: do not ship any TCGA model as a leukaemia
  predictor.
- The top genes are pseudogenes and uncharacterised transcripts - not
  leukaemia biology (no CD34, KIT, FLT3, NPM1-type markers on top).
  Pseudogenes are exactly the features most sensitive to differences in
  library prep and sample handling between projects.
- No same-project control exists in this data: GTEx has no leukaemia,
  TCGA-LAML has no normal blood. The confound cannot be checked away
  inside the dataset - it took outside samples (breast, muscle) to
  expose it.
- Different disease from Rahi (AML, not ALL) and different platform, so
  the two models are not interchangeable and their genes cannot be
  compared directly.

## The dataset differences that matter

1. **Disease:** Rahi is ALL (lymphoid, mostly childhood), TCGA is AML
   (myeloid, mostly adult). A model trained on one does not predict the
   other.
2. **Platform:** microarray vs RNA-seq. Different feature spaces
   (probes vs Ensembl genes), different noise, different scale.
3. **Controls:** Rahi's controls are real normal blood samples from the
   same kind of study as the cases (GEO microarray). TCGA+GTEx controls
   are normal blood from a different project than the cases - and the
   project difference turned out to be bigger than the disease
   difference.
4. **Size vs trust:** TCGA+GTEx is bigger and cleaner on every
   technical measure, and still the less trustworthy classifier. Size
   does not fix a confounded design.

## Why either works better than the other

- **For detecting leukaemia:** Rahi works better. Its signal survived
  the hardest check available (same-study). TCGA+GTEx's perfect score
  failed the equivalent check (cross-tissue) completely.
- **For data quality and scale:** TCGA+GTEx works better. RNA-seq,
  more genes, no missing data, more cases. If the batch problem were
  fixed (batch correction, or a control cohort from the same project),
  it would be the stronger base.
- **For the front-end:** build on Rahi (AdaBoost+SMOTE, the v3 champion).
  State its limits plainly: ALL only, Normal recall 0.80, threshold 0.5,
  microarray, small normal set. Do not ship the TCGA model as a leukaemia
  predictor - it would call a breast tumour leukaemia.

## What would fix TCGA+GTEx

- Batch correction (e.g. ComBat) on the combined matrix, then re-test
  with the same cross-tissue check - the check, not the ROC-AUC, is the
  pass mark.
- Or a control cohort from TCGA itself (TCGA has normal samples for
  other cancers, but not normal blood - so a same-project blood control
  does not exist in TCGA; the honest fix is a different dataset).
- Or train on Rahi-style data only and use TCGA+GTEx as an external
  validation set after correction - never as the training set alone.

## Files

- Rahi: `src/train_rahi_v2.py`, `results/rahi_v2_metrics.json`,
  `src/train_rahi_v3.py`, `results/rahi_v3_metrics.json`,
  `RAHI_DEEP_DIVE.md`, `RAHI_V3.md`
- TCGA (own repo:
  [leukemia-tcga-gtex](https://github.com/0verdoz/leukemia-tcga-gtex)):
  `src/train_tcga.py`, `results/tcga_v1_metrics.json`,
  `src/evaluate_tcga.py`, `results/tcga_deepdive.json`
- Reproduction (separate repo:
  [leukemia-reproduction](https://github.com/0verdoz/leukemia-reproduction))
