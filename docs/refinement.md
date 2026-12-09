# Local refinement

The first estimator is trained on simulations spread over the whole prior box, so only a few of
them land near your data's parameters. Refinement trains a second estimator on simulations
from a **small box around your estimate**. All of those simulations are close to the truth, so it
is like having many more simulations exactly where they matter.

```python
est = sl.Estimator(model).fit(L=20_000)
refined = est.refine(data)                 # one more round: 20,000 simulations in a small box
refined.table()                            # the estimate by round, and the final box
refined.estimate                           # the refined estimate (a Series)
refined.estimator.summary(data)            # bootstrap standard errors from the refined estimator
```

The price is one more training, and the refined estimator serves only this dataset. Keep the
first estimator for everything else.

## How the box is chosen

| `box=` | the box | when to use |
|---|---|---|
| `"bootstrap"` *(default)* | the 99% bootstrap interval around the estimate, widened 1.5 times | adapts to how well each parameter is identified at *this* estimate |
| `"rmse"` | the estimate ± 4 × the validation RMSE | simple and free; but the RMSE is an average over the whole box |

The bootstrap rule simulates B = 200 datasets at the estimate and re-estimates them, the same work
as a bootstrap standard error. Every box is clipped to the prior box, and is never narrower than
1% of the prior range.

**Edge check.** If the refined estimate lands within 5% of a side of its box, the box probably
missed the truth. simlearn then moves that side out by one box width and redoes the round, at most
twice. A side that is already the prior's own bound is left alone. `refined.rounds["widened"]`
records how often this happened.

## Options

| option | default | meaning |
|---|---|---|
| `rounds` | 2 | total rounds, including the first estimator; 3 refines twice |
| `box` | `"bootstrap"` | the box rule above |
| `L` | the first round's size | simulations per extra round |
| `level`, `inflate`, `B` | 0.99, 1.5, 200 | bootstrap box: interval level, widening factor, datasets |
| `width` | 4 | RMSE box: half-width in validation RMSEs |
| `edge`, `max_retries` | 0.05, 2 | edge check: tolerance and how many times to widen |
| `seed` | 0 | randomness of the extra rounds |

```python
refined = est.refine(data, rounds=3, L=10_000)       # two extra rounds of 10,000
refined = est.refine(data, box="rmse", width=3)
```

Each extra round trains the same learner with the same hyperparameters. It also works for the set
network, whose input is the units instead of the moments.

## Does it help on my model?

Evaluate it. `evaluate(..., refine=...)` refines the first `n_refine` datasets (one training each)
and reports, for every round:

* the average nRMSE over the refined datasets;
* `box_coverage`, the share of refinement boxes that contained the true parameters. It should be
  close to 1, and refinement cannot fix a box that missed;
* the extra seconds per dataset (0 for round 1, whose estimator is shared by all datasets).

```python
report = est.evaluate(n=200, truth=model.truth, refine={"L": 10_000}, n_refine=10)
report.refinement_table()
sl.plots.refinement(report)
```

Refinement pays off when the first estimator is far from accurate: wide boxes, many parameters,
few simulations. When round 1 is already precise (a probit with 20,000 simulations, say), a second
round with fewer simulations can be slightly worse; the table tells you which case you are in.

Pass options as a dict (`refine={"rounds": 3, "box": "rmse"}`) or `refine=True` for the defaults.
The per-dataset rows (estimate, truth, box, whether the box contained the truth) are in
`report.refinement`.

## Lower level

`sl.refine(est, inputs, ...)` does the same from a moment vector, or from units for the set
network, instead of a data dict. `sl.refine` is also what `Estimator.refine` calls.
