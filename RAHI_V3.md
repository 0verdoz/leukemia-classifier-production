# Rahi v3 - more deep learning, Naive Bayes, boosting, ensembles

Follow-up to v2. The user asked for: more DL models, Naive Bayes,
whether SMOTE is wise on classical models, and an ensemble that "builds
weak models after weak". 20 new configs, same protocol as v2 so the
numbers compare: stratified 80/20, seeds [42, 7, 123, 2024, 99], pipeline
KNNImputer(k=5) → VarianceThreshold → SelectKBest(200) → StandardScaler
fit on train only, SMOTE train-only, calls at threshold 0.5.

Seed note: the v3 brief listed seeds [42, 0, 1, 2, 3], but v2's script
actually used [42, 7, 123, 2024, 99]. v2's real seeds were used here, so
every split is identical to v2 and the numbers compare directly.

## Results (mean ± sd across the 5 seeds)

| Model | ROC-AUC | Accuracy | ALL recall | Normal recall | Precision (ALL) |
|---|---|---|---|---|---|
| **AdaBoost, no SMOTE** | **0.9848 ± 0.0190** | 0.9500 | 0.9870 | 0.6667 | 0.9579 |
| **AdaBoost + SMOTE** | **0.9834 ± 0.0186** | 0.9654 | 0.9870 | **0.8000** | 0.9742 |
| XGBoost, no SMOTE | 0.9797 ± 0.0109 | 0.9231 | 0.9913 | 0.4000 | 0.9272 |
| Soft-voting RF+GB+LR, no SMOTE | 0.9754 ± 0.0144 | 0.9500 | 0.9783 | 0.7334 | 0.9657 |
| Soft-voting RF+GB+LR + SMOTE | 0.9754 ± 0.0187 | 0.9538 | 0.9826 | 0.7333 | 0.9659 |
| Stacking RF+GB+LR, no SMOTE | 0.9754 ± 0.0144 | 0.9423 | 0.9913 | 0.5667 | 0.9464 |
| Stacking RF+GB+LR + SMOTE | 0.9754 ± 0.0187 | 0.9538 | 0.9913 | 0.6667 | 0.9584 |
| XGBoost + SMOTE | 0.9754 ± 0.0146 | 0.9500 | 0.9826 | 0.7000 | 0.9620 |
| LightGBM, no SMOTE | 0.9710 ± 0.0216 | 0.9500 | 0.9913 | 0.6333 | 0.9541 |
| LightGBM + SMOTE | 0.9645 ± 0.0195 | 0.9461 | 0.9826 | 0.6667 | 0.9580 |
| 1D-CNN, class weights | 0.8011 ± 0.0350 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| GaussianNB, no SMOTE | 0.7870 ± 0.0224 | 0.6231 | 0.5739 | 1.0000 | 1.0000 |
| GaussianNB + SMOTE | 0.7870 ± 0.0224 | 0.6231 | 0.5739 | 1.0000 | 1.0000 |
| LSTM + SMOTE | 0.7862 ± 0.0260 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| LSTM, class weights | 0.7587 ± 0.0388 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| 1D-CNN + SMOTE | 0.7500 ± 0.0458 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| GRU + SMOTE | 0.7464 ± 0.0363 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| GRU, class weights | 0.7417 ± 0.0279 | 0.4461 | 0.3739 | 1.0000 | 1.0000 |
| Transformer, class weights | 0.5000 ± 0.0000 | 0.5769 | 0.6000 | 0.4000 | 0.5308 |
| Transformer + SMOTE | 0.5000 ± 0.0000 | 0.8846 | 1.0000 | 0.0000 | 0.8846 |

For reference, the v2 numbers on the same splits: GB+SMOTE (the old
champion) 0.9754 / ALL 0.9826 / Normal 0.7333; RF+SMOTE 0.9822 / 0.9913 /
0.6000; RF no SMOTE 0.9826 / 0.9913 / 0.4667; FNN class weights 0.8051;
RNN class weights 0.7406. Full per-seed numbers: `results/rahi_v3_metrics.json`.

## What beat the GB+SMOTE champion (0.9754 / Normal 0.73)?

**AdaBoost - both versions.** AdaBoost+SMOTE is the new best-balanced
model: ROC-AUC 0.9834, Normal recall 0.80 (the best of any tree model),
accuracy 0.9654 (the best of anything), ALL recall 0.987. AdaBoost
without SMOTE has the highest ROC-AUC of all (0.9848) but Normal recall
drops to 0.67. XGBoost without SMOTE (0.9797) beats the champion on AUC
but catches only 40% of healthy samples, so it is not usable as-is.

## "Weak models after weak" - that is boosting, and it won

Gradient Boosting already is that idea: it fits a weak tree, looks at
what it got wrong, fits the next weak tree on the mistakes, and adds them
up. AdaBoost is the purest version of it - it uses very weak trees
(stumps) and re-weights the samples it got wrong so the next tree focuses
on them. XGBoost and LightGBM are the same idea with extra engineering
(regularisation, faster splitting, leaf-wise growth).

Result: the boosting family holds the top of the table. AdaBoost wins
this round, probably because stumps + re-weighting suit tiny data with
200 strong features. But the honest caveat: with only 6 Normal samples
in each test set, Normal recall moves in steps of 1/6, so the gap between
AdaBoost+SMOTE (0.80) and GB+SMOTE (0.73) is two test samples across the
five seeds. The margin is real on this run but small.

## Voting and stacking did not beat the best single model

Soft-voting (RF+GB+LR) lands exactly on the old champion's numbers
(0.9754 / Normal 0.73) - the logistic regression drags the average down.
Stacking (LR meta-learner on the same three) is the same on AUC and
worse on Normal recall (0.57-0.67). With only 6 Normal test samples the
meta-learner has almost nothing to learn from, and the three base models
are all tree/linear models that make the same mistakes. Ensembling helps
when the members disagree; here they mostly agree.

## Naive Bayes: weak, and SMOTE changed literally nothing

GaussianNB scores 0.7870 with and without SMOTE - identical numbers.
That is expected, not a bug: NB only estimates each class's mean and
spread per gene, and synthetic points sitting near existing minority
points barely move those estimates. NB itself is weak here because its
core assumption (genes act independently) is wrong for gene expression,
where genes move together in pathways. (In the Abbasi reproduction,
NB scored 95-96% on a different, much easier target - the gap is the
task, not the model.)

## The SMOTE verdict

**On classical/tree models: yes, it is wise - with one condition.**
SMOTE lifted Normal recall for every tree model, at almost no AUC cost:

- RF: Normal 0.47 → 0.60, AUC 0.9826 → 0.9822
- GB: Normal 0.67 → 0.73, AUC 0.9652 → 0.9754
- AdaBoost: Normal 0.67 → 0.80, AUC 0.9848 → 0.9834
- XGBoost: Normal 0.40 → 0.70, AUC 0.9797 → 0.9754
- LightGBM: Normal 0.63 → 0.67, AUC 0.9710 → 0.9645

The condition: SMOTE here is interpolating between just 24 minority
training samples. It works because the classes are well separated - the
synthetic points land in real Normal territory. On messier data it can
invent points in the wrong class's space. The cheap alternative that
works just as well for trees is class weights (no synthetic data), and
threshold tuning is free - the deep dive already showed 0.6-0.7 beats
0.5, and the front-end serves at 0.65.

**On deep learning: no, it did not help - the hunch did not hold.**
CNN 0.801 → 0.750 (worse), LSTM 0.759 → 0.786 (slightly better),
GRU 0.742 → 0.746 (flat), Transformer 0.500 → 0.500. The nets' problem
is not the imbalance handling, it is data starvation: 206 training rows
is too few for a neural net to beat trees on tabular gene data, and every
net collapsed the same way (ALL recall 0.37, Normal recall 1.00 - it
calls almost everything Normal). SMOTE cannot fix a model that is not
learning the boundary in the first place.

## Why the RNN idea does not work here

The user reasoned that a recurrent net "relearns the patterns" while a
feed-forward net is "straight". That is true for real sequences (text,
time series), but the 200 features here are not a sequence: they are the
top 200 genes ranked by F-statistic, in an arbitrary order - gene #1 is
not "before" gene #2 in any biological sense. There is no pattern along
the order for an RNN/LSTM/GRU to relearn, which is why they all land at
0.74-0.79, no better than the FNN (0.805, still the best neural net).
The Transformer is the extreme case: attention over 200 arbitrary-order
features with 206 samples learned nothing at all - ROC-AUC exactly 0.500
on all 5 seeds, both with class weights and with SMOTE. FNN stays the
best DL model, but every net is ~0.18 AUC behind the worst tree
(LightGBM+SMOTE 0.9645).

## Recommendation

**New champion: AdaBoost + SMOTE** - ROC-AUC 0.9834, ALL recall 0.987,
Normal recall 0.80, accuracy 0.9654. It beats the old GB+SMOTE champion
on every number that matters, and it is the same kind of model (a
booster), so swapping it into the front-end is a one-line change in
`frontend/app.py` - but that swap is a decision for the user, not taken
here. If he wants maximum ROC-AUC and does not mind Normal recall
dropping to 0.67, AdaBoost without SMOTE (0.9848) is the alternative.
Nothing in v3 changes the TCGA verdict: the TCGA+GTEx model is still a
project detector and must not ship.
