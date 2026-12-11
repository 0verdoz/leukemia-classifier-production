# Leukaemia in general - scoping note (draft, 2026-12-01)

User question (2026-12-01 16:33 UTC): the Rahi classifier is purely ALL -
what if he wants leukaemia in general?

## Short answer

Yes, it is doable on ONE dataset, on ONE platform - the MILE study,
GEO GSE13159. That is the clean route. Do NOT build it by combining
Rahi (ALL) + TCGA (AML) + GTEx (healthy): the TCGA+GTEx batch test
already proved that combination learns the project, not the disease
(92% of breast tumours called leukaemia).

## Route A (recommended): MILE / GSE13159, 5-class

- Source: Microarray Innovations in LEukemia (MILE) study,
  Haferlach et al. 2010, J Clin Oncol 28:2529-2537.
  GEO accession GSE13159.
- Platform: Affymetrix Human Genome U133 Plus 2.0 - the SAME platform
  as the Rahi GSE13159 subset (90 ALL + 30 Normal already in Rahi).
- Scale: Stage I 2,143 retrospectively collected samples; 2,096 passed
  quality control; final cohort 3,252 across both stages.
- Classes (18 in the paper, collapsible to 5): ALL subtypes (C1-C8),
  AML subtypes (C9-C14), CLL (C15), CML (C16), MDS (C17),
  non-leukaemic / healthy bone marrow (C18).
- Published benchmark: 92.1% concordance with the gold-standard
  diagnosis over the 18 classes (average of three 30-fold
  cross-validations), 99.4% call rate; CLL 99.2%, CML 95.2% in Stage II.
  A 5-class model should beat that - collapsing subtypes removes the
  hardest confusions (C7-C8 in ALL, C12/C14 in AML).
- Tissue: bone-marrow mononuclear cells, untreated patients at diagnosis.
  Note the shift vs Rahi: Rahi is also microarray, but the front-end's
  "patient record" explanation would need a bone-marrow note.

## Quick-start subset (already packaged)

- Bioconductor `leukemiasEset`: 60 bone-marrow samples, ALL / AML /
  CLL / CML / non-leukaemia, same Affymetrix platform, 20,172 Ensembl
  genes, RMA-normalised. Good for a same-day pilot to prove the
  5-class pipeline works; far too small (about 12 per class) to ship.
- Full GSE13159 is the real build. Its exact per-class counts in the
  GEO series matrix still need checking on download - do not quote
  them until verified.

## Honest limits to state up front

1. Overlap with Rahi: Rahi's 120 GSE13159 samples (90 ALL + 30 Normal)
   are a subset of MILE. A MILE general model reuses them, so it
   cannot be presented as independent validation of the Rahi model.
2. Same-study healthy problem, again: check where the C18 controls
   come from before claiming a clean healthy boundary.
3. 11 labs, 3 continents: lab/site is a batch variable inside MILE too.
   Needs a leave-one-lab-out or leave-one-site-out check, same as the
   Rahi leave-one-GEO-out check.
4. Microarray only: a model trained here does not transfer to RNA-seq
   (TCGA/GTEx) without harmonisation - the batch lesson again.

## Route B (not recommended): combine existing datasets

Rahi ALL + TCGA AML + GTEx healthy (+ a CLL/CML source) in one
multi-class model. Rejected as the primary route: three different
platforms/projects, and the TCGA+GTEx experiment already showed the
model learns project identity. Only worth it with explicit batch
correction (e.g. ComBat) and a cross-tissue negative control, and
even then the MILE route is cleaner.

## What the build would look like (little steps, same pattern)

1. Download GSE13159 series matrix + phenotype; verify per-class counts.
2. Pilot on `leukemiasEset` (60 samples) - 5-class pipeline, same
   recipe (KNN impute → variance filter → SelectKBest → scaler;
   trees + SMOTE; per-class recall, confusion matrix).
3. Full GSE13159 run, 5-class and 18-class; leave-one-lab-out check.
4. Compare with Rahi ALL-only and TCGA AML-only; state overlap.
5. Front-end: second model behind a "which leukaemia?" page, or a
   separate repo - his call. The current front-end stays ALL-only
   until then.

## Sources (checked 2026-12-01)

- Haferlach et al. 2010, MILE final report:
  https://ashpublications.org/blood/article/112/11/753/74938/The-Clinical-Utility-of-Microarray-Based-Gene
- Bioconductor leukemiasEset (60 samples, 5 classes, Affymetrix
  HG-U133 Plus 2.0): https://bioconductor.org/packages/leukemiasEset/
- Rahi deep dive (GSE13159 = 90 ALL + 30 Normal, all Rahi normals
  from this study): ~/workspace/github/leukemia-classifier/RAHI_DEEP_DIVE.md
- TCGA+GTEx batch artefact (why Route B is not the primary route):
  ~/workspace/github/leukemia-classifier/COMPARISON.md
