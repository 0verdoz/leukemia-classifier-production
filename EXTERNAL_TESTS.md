# External and unseen-data tests - confusion matrices

## What this is

The Abbasi paper claimed to predict leukaemia, but its data has no
healthy controls, so it cannot - its models predict a specimen flag,
not leukaemia. The aim of this project is to build classifiers that
actually predict leukaemia, and to test them honestly on data they
have not seen.

Two classifiers, two different diseases, two different datasets:
- **leukemia-classifier (Rahi)** predicts Acute Lymphoblastic
  Leukaemia, ALL, against normal blood. 258 samples, 228 ALL and
  30 Normal.
- **leukemia-tcga-gtex** predicts Acute Myeloid Leukaemia, AML,
  against normal blood. 243 samples, 173 LAML and 70 GTEx whole blood.

Different datasets give different recalls, and the two models are
not interchangeable - a model trained on ALL does not predict AML,
and the other way round. To predict leukaemia as a whole, the
datasets would have to be combined into one predictor. That is not
done here; each classifier is tested on its own task.

## How to read a confusion matrix - in plain words

Imagine a doctor's test given to 260 people. 230 of them have ALL
and 30 are healthy. The test says "ALL" or "Normal" for each person.
Four things can happen:

- **TP (true positive) - the test found a sick person.** The person
  has ALL and the test says ALL. This is a correct catch. AdaBoost:
  227.
- **FN (false negative) - the test missed a sick person.** The person
  has ALL but the test says Normal. This is the dangerous mistake:
  a sick person is sent home. AdaBoost: 3.
- **TN (true negative) - the test cleared a healthy person.** The
  person is healthy and the test says Normal. This is a correct
  all-clear. AdaBoost: 24.
- **FP (false positive) - the test wrongly flagged a healthy
  person.** The person is healthy but the test says ALL. This is a
  false alarm: worry and extra tests for someone who is fine.
  AdaBoost: 6.

So out of 260 people, AdaBoost got 251 right (227 sick found + 24
healthy cleared) and 9 wrong (3 sick missed + 6 healthy falsely
flagged). Accuracy is just the share right: 251 out of 260.

Why the two mistakes are not equal: a missed sick person (FN) is
worse than a false alarm (FP), because the sick person goes
untreated. A good test keeps both low, but if you must choose, you
would rather have false alarms than missed cases. That is why the
tables show all four numbers instead of one score: a single
accuracy number hides which mistake a model makes.

For Rahi the positive class is ALL. For TCGA the positive class is
LAML. Every call uses threshold 0.5, the same threshold the v2 and
v3 numbers were measured at.

## How the numbers were made

Same 5 seeds as v2/v3 and train_tcga.py: 42, 7, 123, 2024, 99.
Same pipeline everywhere: KNN impute, variance filter, SelectKBest
200 genes, scaler, all fit on train only. SMOTE, where used, is
applied to training data only.

- Classical models (trees, linear models, Naive Bayes, ensembles)
  were refit from the raw data with the exact v2/v3 and train_tcga.py
  recipes, and the refit was cross-checked against the recorded
  per-seed results: every refit matched the recorded numbers exactly.
- Deep-learning models (FNN, RNN, 1D-CNN, LSTM, GRU, Transformer)
  were not refit. Their confusion matrices were rebuilt from the
  recorded per-seed recalls in the results JSONs, and the rebuild was
  verified exactly: for every seed the rebuilt accuracy and precision
  match the recorded values to 4 decimals. Nothing was estimated or
  guessed; a config whose rebuild failed would be reported as
  missing, and none failed.

Full numbers, including per-seed and per-study breakdowns, are in
`results/confusion_matrices.json` in each repo. The code that made
them is `src/compute_confusion.py` in each repo.

## Rahi (ALL) - held-out test sets, pooled across 5 seeds

Each seed holds out 52 samples (46 ALL, 6 Normal). Pooled n = 260
(230 ALL, 30 Normal). Sorted best first.

| Model | TP | FP | TN | FN | Correct out of 260 | Accuracy |
|---|---|---|---|---|---|---|
| AdaBoost + SMOTE | 227 | 6 | 24 | 3 | 251 | 0.9654 |
| Gradient Boosting + SMOTE | 226 | 8 | 22 | 4 | 248 | 0.9538 |
| Voting + SMOTE | 226 | 8 | 22 | 4 | 248 | 0.9538 |
| Stacking + SMOTE | 228 | 10 | 20 | 2 | 248 | 0.9538 |
| AdaBoost, no SMOTE | 227 | 10 | 20 | 3 | 247 | 0.9500 |
| XGBoost + SMOTE | 226 | 9 | 21 | 4 | 247 | 0.9500 |
| LightGBM, no SMOTE | 228 | 11 | 19 | 2 | 247 | 0.9500 |
| Voting, no SMOTE | 225 | 8 | 22 | 5 | 247 | 0.9500 |
| Random Forest + SMOTE | 228 | 12 | 18 | 2 | 246 | 0.9462 |
| LightGBM + SMOTE | 226 | 10 | 20 | 4 | 246 | 0.9462 |
| Stacking, no SMOTE | 228 | 13 | 17 | 2 | 245 | 0.9423 |
| Gradient Boosting, no SMOTE | 223 | 10 | 20 | 7 | 243 | 0.9346 |
| Random Forest, no SMOTE | 228 | 16 | 14 | 2 | 242 | 0.9308 |
| XGBoost, no SMOTE | 228 | 18 | 12 | 2 | 240 | 0.9231 |
| Transformer + SMOTE | 230 | 30 | 0 | 0 | 230 | 0.8846 |
| GaussianNB + SMOTE | 132 | 0 | 30 | 98 | 162 | 0.6231 |
| GaussianNB, no SMOTE | 132 | 0 | 30 | 98 | 162 | 0.6231 |
| RNN, class weights | 141 | 12 | 18 | 89 | 159 | 0.6115 |
| Transformer, class weights | 138 | 18 | 12 | 92 | 150 | 0.5769 |
| Logistic Regression + SMOTE | 117 | 0 | 30 | 113 | 147 | 0.5654 |
| Logistic Regression, no SMOTE | 96 | 0 | 30 | 134 | 126 | 0.4846 |
| FNN, class weights | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| FNN + SMOTE | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| RNN + SMOTE | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| 1D-CNN, class weights | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| 1D-CNN + SMOTE | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| LSTM, class weights | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| LSTM + SMOTE | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| GRU, class weights | 86 | 0 | 30 | 144 | 116 | 0.4462 |
| GRU + SMOTE | 86 | 0 | 30 | 144 | 116 | 0.4462 |

Reading it: the best model, AdaBoost + SMOTE, gets 251 right out
of 260. Its mistakes are 6 normal samples called ALL and 3 ALL
samples missed. The trees are all close together at the top
(240 to 251 out of 260); SMOTE helps each of them a little.
Logistic Regression and Naive Bayes never raise a false alarm
(FP 0, all 30 Normals correct) but miss most of the ALL samples
(FN 98 to 134). The neural nets are the worst of all: most of them
call almost everything Normal (86 ALL found, 144 missed, 0 false
alarms), which is why their accuracy sits below 0.5 even though
they get every Normal right. The one exception, Transformer +
SMOTE, does the opposite: it calls everything ALL (230 found, 0
missed, but all 30 Normals wrongly called ALL).

## Rahi (ALL) - leave-one-study-out (LOGO)

Train on 7 GEO studies, test on the 8th. Pooled over the 7 studies
that can be held out: n = 138, all ALL. FP and TN are 0 for every
model here, because no Normal sample is in any held-out study.

| Model | TP | FN | Correct out of 138 | Accuracy |
|---|---|---|---|---|
| AdaBoost + SMOTE | 138 | 0 | 138 | 1.0000 |
| AdaBoost, no SMOTE | 138 | 0 | 138 | 1.0000 |
| Gradient Boosting + SMOTE | 138 | 0 | 138 | 1.0000 |
| Gradient Boosting, no SMOTE | 138 | 0 | 138 | 1.0000 |
| Random Forest + SMOTE | 138 | 0 | 138 | 1.0000 |
| Random Forest, no SMOTE | 138 | 0 | 138 | 1.0000 |
| XGBoost + SMOTE | 138 | 0 | 138 | 1.0000 |
| XGBoost, no SMOTE | 138 | 0 | 138 | 1.0000 |
| LightGBM + SMOTE | 138 | 0 | 138 | 1.0000 |
| LightGBM, no SMOTE | 138 | 0 | 138 | 1.0000 |
| GaussianNB + SMOTE | 138 | 0 | 138 | 1.0000 |
| GaussianNB, no SMOTE | 138 | 0 | 138 | 1.0000 |
| Logistic Regression + SMOTE | 99 | 39 | 99 | 0.7174 |
| Logistic Regression, no SMOTE | 91 | 47 | 91 | 0.6594 |

GSE13159 cannot be held out: all 30 Normal samples live there, so
a training fold without it has no Normal class at all.

Reading it: every tree model and Naive Bayes catch all 138 ALL
samples from studies they never saw. The ALL signal travels across
studies, which is the honest generalisation test this dataset
allows. Logistic Regression does not travel: it is all or nothing
per study. Without SMOTE it scores 14/14 on GSE11877, 14/14 on
GSE28460 and 63/63 on GSE79533, but 0/20 on GSE13351, 0/4 on
GSE19475, 0/15 on GSE26713 and 0/8 on GSE60926. With SMOTE it
picks up GSE60926 (8/8) and still misses the other three studies
completely. A model that scores 100% on one study and 0% on the
next has learned the study, not the disease.

## TCGA (AML) - held-out test sets, pooled across 5 seeds

Each seed holds out 49 samples (35 LAML, 14 GTEx). Pooled n = 245
(175 LAML, 70 GTEx). Sorted best first.

| Model | TP | FP | TN | FN | Correct out of 245 | Accuracy |
|---|---|---|---|---|---|---|
| Random Forest, no SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| Random Forest + SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| Gradient Boosting, no SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| Logistic Regression, no SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| Logistic Regression + SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| FNN + SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| RNN + SMOTE | 175 | 0 | 70 | 0 | 245 | 1.0000 |
| FNN, class weights | 174 | 0 | 70 | 1 | 244 | 0.9959 |
| RNN, class weights | 174 | 0 | 70 | 1 | 244 | 0.9959 |
| Gradient Boosting + SMOTE | 175 | 2 | 68 | 0 | 243 | 0.9918 |

Reading it: on held-out data the TCGA models look perfect, 243 to
245 right out of 245. But this test keeps the same split as the
training data: every LAML sample comes from TCGA and every control
comes from GTEx. A model that has learned to tell the two projects
apart scores perfectly here without learning any leukaemia biology.
That is why the held-out table on its own proves almost nothing for
this dataset, and why the next test matters more.

## TCGA (AML) - cross-tissue external test

50 TCGA breast tumours plus 50 GTEx skeletal-muscle samples. Neither
is LAML and neither is blood. Every sample here is NOT LAML, so
TP = 0 and FN = 0 by construction for every model. The FP column is
the whole story: a false positive is a sample from another project
wrongly called leukaemia. The champion is Gradient Boosting + SMOTE
on the seed-42 pipeline, the same setup as the earlier batch test.

| Model | TP | FP | TN | FN | Correct out of 100 | Accuracy | Mean P(LAML) on breast tumours | Mean P(LAML) on muscle |
|---|---|---|---|---|---|---|---|---|
| Random Forest + SMOTE | 0 | 0 | 100 | 0 | 100 | 1.0000 | 0.09 | 0.06 |
| Logistic Regression + SMOTE | 0 | 0 | 100 | 0 | 100 | 1.0000 | 0.01 | 0.00 |
| Gradient Boosting, no SMOTE | 0 | 45 | 55 | 0 | 55 | 0.5500 | 0.90 | 0.00 |
| Gradient Boosting + SMOTE (champion) | 0 | 46 | 54 | 0 | 54 | 0.5400 | 0.92 | 0.00 |

Reading it: this is the test that splits the models apart.
Gradient Boosting calls 46 of 50 breast tumours leukaemia, and
confidently (mean probability 0.92). It calls all 50 muscle samples
correctly, so it is not guessing at random: it has learned "TCGA
means leukaemia". That is the project detector, and it is why the
1.0000 held-out score cannot be trusted as leukaemia biology for
the Gradient Boosting champion.

Random Forest and Logistic Regression pass this same check: 0 of 50
breast tumours called leukaemia, and confidently (mean probability
0.09 and 0.01, far below the 0.5 call line). This is new, and it
changes the verdict in one important way: the project-detector
problem belongs to the Gradient Boosting model, not to every model
on this data. But passing this one check does not prove Random
Forest or Logistic Regression learned real leukaemia biology
either. The check only tests one direction of the confound (TCGA
samples that are not leukaemia). The other direction cannot be
tested at all: there is no GTEx sample with leukaemia and no TCGA
normal blood sample in this data. Until a same-project control
exists, the honest statement is that the TCGA models disagree on
external data, and the perfect held-out scores are not proof of
anything on their own.

## The two honest limits

1. **There is no external Normal data anywhere for Rahi.** All 30
   Normal samples come from one study, GSE13159. The FP and TN
   numbers in the Rahi tables come only from those same 30 samples
   recycled across the 5 seeds, and the LOGO test cannot test
   Normals at all (every held-out study is ALL-only). So the
   false-positive rate on unseen Normal blood is untested, and the
   251-out-of-260 headline rests on 30 Normal samples. The one
   reassurance is the same-study check from the deep dive: inside
   GSE13159 alone, Gradient Boosting still scores 0.987 with
   Normal recall 0.97, so the boundary is real inside that study.
2. **The TCGA held-out scores are not trustworthy on their own.**
   The cross-tissue test shows the Gradient Boosting champion is a
   project detector (46 of 50 breast tumours called leukaemia).
   Random Forest and Logistic Regression pass that check, but no
   test in this data can show whether they learned leukaemia or
   just a different project boundary. Do not ship any TCGA model
   as a leukaemia predictor.

## What to take from this

- Best Rahi model on unseen data: AdaBoost + SMOTE, 251 correct
  out of 260 (TP 227, FP 6, TN 24, FN 3). The served front-end
  uses this model at threshold 0.5.
- The Rahi ALL signal is real across studies: every tree model
  catches 138 out of 138 ALL samples from studies it never saw.
  Logistic Regression does not travel (91 to 99 out of 138,
  all or nothing per study).
- The neural nets are the weakest Rahi models on unseen data:
  most call almost everything Normal (86 ALL found, 144 missed).
  Transformer + SMOTE does the opposite and calls everything ALL.
- The TCGA held-out tables look perfect (243 to 245 out of 245)
  and mean little, because the project split stays in the test
  set. The cross-tissue test is the real one: Gradient Boosting
  fails it (54 out of 100), Random Forest and Logistic Regression
  pass it (100 out of 100) - but passing one external check is
  not proof of leukaemia biology.
- The two classifiers answer different questions (ALL vs AML),
  on different data, with different recalls. Neither is a
  whole-leukaemia predictor; that would need the datasets
  combined, which is a separate project.
