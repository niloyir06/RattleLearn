# RattleLearn

A machine-learning library in the style of [scikit-learn](https://scikit-learn.org), written in
[Rattle](https://github.com/anthropics/rattle), a Rust-like language with machine-checked proofs.

Every public function of the library has a contract that says exactly what it returns, down to the last bit, and the build fails
unless every contract is proved. The only exceptions are two helpers that choose the faster of two ways to the same result. The results are also tested against scikit-learn's.

```rattle
pub fn fit(rows: &[Vec<F>], width: usize) -> StandardScaler
    ensures means { result.means ≡ specs.means rows.now width }
    ensures scales { result.scales ≡ specs.deviations rows.now width }
```

This is an experiment, not a finished product. It has no Python interface: you use it from Rattle.

## What it has

| | |
|---|---|
| **Linear models** | least squares, ridge, lasso, elastic net, logistic regression for two or more classes, Poisson, gamma and Tweedie regression, Huber and quantile regression |
| **Trees** | decision trees for classes and for numbers (with pruning, and random features if you like), random forests, extremely randomized trees, histogram gradient boosting with early stopping, by the loss or by a score of your choice |
| **Support vector machines** | with linear, radial and polynomial kernels, for classes and for numbers, and faster ones that are linear only |
| **Models from models** | voting, averaging, bagging and stacking of any models |
| **Other models** | nearest neighbours (with a search tree where that is faster, and votes weighed by distance if you like), Gaussian naive Bayes, isotonic regression, mixtures of normal distributions |
| **Outliers** | isolation forests, local outlier factors |
| **Clustering** | k-means with k-means++, several starts, a tolerance and row weights, DBSCAN with row weights if you like, hierarchical clustering (Ward, average, complete and single linkage) |
| **Text** | word counts and TF-IDF as sparse rows, with naive Bayes and logistic regression for them. Pipelines, cross-validation and grid search take texts too, also rows with both texts and numbers |
| **Preparing data** | scalers, filling gaps (by a number for each column or by the nearest rows, or keeping them, for models of trees), one-hot, ordinal and target encoding, polynomial features, bins, ranks and power transforms, PCA, truncated SVD for sparse rows, transformers for each column, the way back from scaled, ranked and projected rows |
| **Choosing columns** | by variance, by scores against the targets, or by what a model goes by |
| **Choosing a model** | pipelines, cross-validation, grid search (by scores of the answers or of the chances), random search and successive halving, folds by class, by group and by time, how much to prune a tree, out-of-bag answers of forests, how many clusters to look for, permutation importance, importances from the splits of trees, partial dependence, chances that are calibrated |
| **Scores** | for classes: accuracy, precision, recall, F1 and F-beta, Jaccard, kappa, Matthews. For chances: ROC and precision-recall curves, their areas, log loss, Brier score, top-k accuracy, the best threshold. For numbers: R², MSE, MAE, median, greatest and relative errors, pinball loss |
| **Scores for clusters** | silhouette, Calinski-Harabasz and Davies-Bouldin. Against known groups: Rand index, plain and adjusted, Fowlkes-Mallows, mutual information, plain, normalized and adjusted, homogeneity, completeness, V-measure |
| **Weights** | for rows and for classes, in most models and scores, and in cross-validation and grid search, for the models alone or for the scores too |
| **Files** | reading CSV text, saving and loading models |

## Example

```rattle
let folds = shuffled_folds(rows.len(), 5, &mut Random::new(42));
let logistic = Logistic { c: F::new(1.0), rounds: 50, tolerance: F::new(1e-8) };
let estimator = Pipeline { transformer: Standardize, estimator: logistic };
let scores = cross_val_score(&estimator, &Accuracy, &rows, &labels, width, &folds, 5);
```

[`example/src/main.rt`](example/src/main.rt) is a short complete program.
[`example/src/table.rt`](example/src/table.rt) goes from a CSV text with gaps to a tuned model that is saved and loaded again.
[`example/src/texts.rt`](example/src/texts.rt) sorts short messages by topic.
[`example/src/tickets.rt`](example/src/tickets.rt) finds urgent messages in a table with a column of text and columns of numbers.
[`example/src/groups.rt`](example/src/groups.rt) finds out how many clusters some points have.
[`example/src/alarms.rt`](example/src/alarms.rt) compares a forest and a support vector machine on data with gaps, joins two models, and
chooses the threshold for an alarm.

## What is proved

- **Results:** each function returns what its definition in `specs/` says, for every input, including NaNs and rows of
  different lengths.
- **Safety:** library functions don't panic and always end. Running out of memory or stack can still stop a program. There are
  two conditions: functions with threads need a lock limit above 2 where they are called, as in `main`, and the start given
  to `sheets::rows` has to be within the text.
- **Threads:** the number of threads never changes a result.
- **No leaks:** in a cross-validation, the rows held out for testing can't influence the model that is tested on them.

That the definitions are the right formulas is tested, not proved. So is how close the results are to exact arithmetic. The
programs in `cli`, `example` and `bench` have no contracts.

## Tests

- 1,819 tests compare the library with scikit-learn, NumPy, pandas and plain Python versions of the definitions.
- `tools/mutants.py` plants 1,237 bugs, one at a time, and checks that the build refuses each of them.

## Speed

With an `o3` build, the library was faster than scikit-learn 1.9.1 in most of the operations timed, on random tables of 100
to 100,000 rows and 3 to 100 columns, and random texts. On small tables that is mostly because scikit-learn spends time in Python. It was
slower at these:

- polynomial features of tables with 50 or 100 columns, from 1,000 rows on: about 1.8 times as long
- at 100,000 rows of 20 columns, about 1.1 times as long: fitting a one-hot encoder, fitting boosting with 4 threads, and
  fitting `ExtraTreesClassifier` with 4 threads, and the PCA transform and one-vs-rest predictions with one thread
- exact PCA of tables with few rows and many columns: 3 to 4 times as long for 100 rows of 100 columns
- text: TF-IDF weights took 1.2 times as long to fit, and some predictions for 10,000 sparse rows up to 1.5 times with one
  thread
- importances from the splits of a forest, which are computed anew from the training rows: 7 times as long at 10,000 rows and 23
  times at 100,000, or 0.07 times as long as the forest's fit
- scores of columns by lines (`f_regression`) at 100,000 rows: 2.8 times as long
- fitting the filler by the nearest rows (2 of the 800 milliseconds that filling takes) at 10,000 rows: 3.7 times as long
- at 100,000 rows with one thread, 1.1 to 1.4 times as long: the median and pinball errors, truncated SVD, and the way back from
  power transforms

Fitting support vector machines took 0.08 to 0.74 times as long as scikit-learn. Voting and stacking were timed with one thread
only. At 10,000 rows, scikit-learn with 4 threads was 1.5 to 1.9 times as fast as that.

`bench/speed.py` repeats the comparison.

## Building

You need x86-64 Linux with AVX2, and Rattle built from source, which takes a few hours. Then:

1. Clone this repository next to Rattle's, so that the folders `rattle` and `RattleLearn` are side by side. If Rattle is
   elsewhere, change its path in `MODULE.bazel`.
2. Prove and build everything: `bazel build //...`
3. Run the examples: `bazel run //example`, `bazel run //example:table`, `bazel run //example:texts`,
   `bazel run //example:tickets`, `bazel run //example:groups` and `bazel run //example:alarms`

For the tests, install `pytest`, `numpy`, `pandas` and `scikit-learn`, and run this from the project's folder:

```bash
python3 -m pytest parity
```

`tools/check.sh` proves everything and then runs the tests. They were run with scikit-learn 1.9.1, and may fail with other
versions.

## Differences from scikit-learn

- Forests and boosting use at most 256 bins for each feature. They and single trees with random features draw their own random
  numbers, so their trees differ. So do extremely randomized trees. Compare their scores, not their trees.
- If a least number of rows is set and none of the features tried allows a cut, trees go on to other features, as scikit-learn's
  documentation says. Its code stops earlier, so its trees can be smaller, above all the extremely randomized ones.
- With weights and `bootstrap`, forests draw all rows alike and then multiply by the weights. scikit-learn 1.9 draws heavy rows more often.
- A fit returns `None` if it doesn't get within its tolerance, instead of giving a warning.
- If two runs of k-means end with the same clusters, the one with the lower inertia is kept, not the first.
- Models don't accept missing values. Fill them first with `Fill`. For forests, boosting and single trees, `Gaps` keeps them instead: each cut
  may send them to either side.
- Sparse rows work with the text features, naive Bayes and logistic regression, not with the other models.
- Scores of clusters are `None` where scikit-learn raises an error: with one cluster, or with one for each row. For rows that
  DBSCAN calls noise, `kinds::marked` gives labels that these scores take.
- Support vector machines have no `probability` setting and no sigmoid kernel. `LinearSVC` and `LinearSVR` don't penalize the intercept.
- Bagging and stacking draw their own samples and folds, so their models differ. Successive halving goes through the rows in an order that you give.
- Outlier scores are positive, and greater ones mean rarer rows. Isolation forests draw their own random numbers.
- `feature_importances_` is a function that needs the training rows again. Scores of columns come without p-values.
- There are no neural networks.

## Layout

Each folder is a crate, with its code in `src/`, its definitions in `specs/` and its proofs in `proofs/`. Start with
`estimators`, which has all models behind one interface, and `model`, which defines that interface. `parity` has the tests,
and `bench` the timings.

## License

Copyright 2026 Niloy Irtisam. Licensed under the [Apache License 2.0](LICENSE).

RattleLearn is not affiliated with scikit-learn or Anthropic.
