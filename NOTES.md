# Leukemia classifier - build notes

Project: real ALL vs normal classifier, then TCGA+GTEx, compare, front-end, ETL.
Decided 2026-12-01. Rahi first.

## Rahi dataset (Zenodo 17008431, 1.2 GB zip)

- File: FINAL_balanced_all_metadata_V2.zip, md5 912220a13ee2255a005429d07f10f256
- 258 samples, 54,675 genes. 228 ALL vs 30 Normal (binary task is 88% / 12% - imbalanced).
- Subtype counts (paper Table 2): ALL_E2A_PBX1 25, ALL_Hyperdiploid 40,
  ALL_MLL_rearranged 20, ALL_other 25, ALL_Ph_positive 18, ALL_TEL_AML1 40,
  B_ALL 30, T_ALL 30, Normal 30. No Hypodiploid samples in the final set.
- Source GEO sets (paper Table 3): GSE13159 120, GSE79533 63, GSE13351 20,
  GSE26713 15, GSE11877 14, GSE28460 14, GSE60926 8, GSE19475 4. GSE13159 is 47%.
- Paper says "8" GEO sets in methods and "13" in intro/conclusion; the source
  table lists 8 and adds to 258. Trust the tables.

## What is inside the zip (from the author's code release, Zenodo 17068577)

- FINAL_balanced_all_expression_V2.csv - genes x samples, RMA-normalized
  microarray intensities (log2 scale, already normalized).
- FINAL_balanced_all_metadata_V2.csv - sample_id, subtype, dataset_id,
  title, source_name_ch1, characteristics_ch1, description, geo_accession.
- FINAL_complete_all_expression_V2.csv + FINAL_complete_all_metadata_V2.csv -
  the unbalanced full data (use later if needed).
- Author's code release (6.6 kB, md5 259fdeb5bc756d91ac56bf469414137b) contains
  only README.md + main.py (which is R code, not Python) + License. It is an
  incremental update script, not a from-scratch build: it expects the previous
  complete CSVs, merges 3 new GEO sets, and re-balances. It references
  ALL_Processing_Pipeline.R which is NOT in the release.
- Dataset license (README.txt in the zip): CC-BY-NC-ND 4.0 - non-commercial,
  no derivatives. Do NOT redistribute the data or modified versions of it in
  the repo; the repo holds code + a download script + citation only.
- Subtypes were assigned by regex on metadata text (translocation/karyotype
  markers; fallback ALL_other; "normal|control" -> Normal).
- Balancing caps: TEL_AML1 40, Hyperdiploid 40, B_ALL 30, T_ALL 30,
  E2A_PBX1 25, ALL_other 25, Ph_positive 20, MLL 20, Hypodiploid 15,
  Normal 30. Random sampling, no seed set - not exactly reproducible.
- Merge rule: only datasets with the same probe count (same platform) merged.

## Pipeline plan (Rahi)

1. Load balanced expression + metadata; label = Normal (30) vs ALL (228).
2. Stratified train/test split held out from the start (e.g. 80/20, seed fixed).
   Feature selection on TRAIN only (variance filter, then univariate / LASSO /
   RF importance) - never on the full data.
3. Models: Logistic Regression, Random Forest, Gradient Boosting + a simple
   neural net. Class weights or SMOTE for the 88/12 imbalance.
4. Report accuracy, precision, recall, F1, ROC-AUC + confusion matrix.
   Accuracy alone lies at 88% majority.
5. Extra check: leave-one-GEO-dataset-out (esp. GSE13159) to see if the model
   generalises across studies or just memorised one study.
6. Do NOT redistribute the raw data in the GitHub repo (1.2 GB, and the
   author's code license is "All Rights Reserved") - repo holds code + a
   download script + README pointing at Zenodo.

## TCGA + GTEx (phase 2)

- Frontiers 2023, fgene.2023.1203345: 150 AML vs 70 GTEx whole-blood controls
  (DE analysis for a prognosis model, not a classifier). Fetch via GDC + GTEx
  portal / UCSC Xena. Known trap: TCGA-vs-GTEx batch effects - harmonise
  carefully (same processing, ComBat or equivalent) or the model learns the
  project, not the cancer.

## v1 results (2026-12-01, src/train_rahi.py)

- Held-out test: 52 samples (46 ALL, 6 Normal). Only 6 normals - Normal
  recall is fragile, one sample swings it 17 points.
- Random Forest: test ROC-AUC 0.989, acc 0.923, recall ALL 1.00, recall
  Normal 0.33 (2/6). Best model; saved to results/rahi_v1_model.pkl.
- Gradient Boosting: test ROC-AUC 0.975, acc 0.904, recall ALL 0.96,
  recall Normal 0.50 (3/6).
- Logistic Regression: test ROC-AUC 0.725, acc 0.538 - weak, over-corrects
  to Normal.
- MLP: test ROC-AUC 0.511, acc 0.885 = the majority rate - predicts ALL for
  everything, learned nothing.
- Value range 0-415,373 (not 0-1 as the first rows suggested); 5,400 missing
  values (0.04%) median-imputed inside the pipeline, fit on train only.
- Next: leave-one-GEO-dataset-out check (esp. GSE13159) before trusting the
  RF/GB numbers.
