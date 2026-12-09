"""Local refinement: a second training round on a small box around one dataset's
estimate.

Round 1 spreads its simulations over the whole prior box Θ, so few land near the
truth and the network must learn the map data → θ everywhere. Round 2 puts all
of them in a small box around the round-1 estimate, where the map is nearly
linear and easy to learn: like having far more simulations exactly where they
matter. The price is amortization: the refined network serves this one dataset.

How the box is chosen (``box=``):

* ``"bootstrap"`` (default): simulate ``B`` datasets at the estimate and
  re-estimate them with the current network. The basic bootstrap interval at
  ``level`` (99%) — which corrects for the network's bias — is widened by
  ``inflate`` (1.5). The box adapts to how well each parameter is identified
  *at this estimate*. Costs B simulations, no training.
* ``"rmse"``: estimate ± ``width`` (4) × the network's validation RMSE. Simple,
  but the RMSE is an average over the whole prior box, not local.

Warm start (``warm_start=True``, default): ``nn`` and ``setnet`` start from the
previous round's weights, rescaled to preserve the network's predictions before
clipping. The time saved depends on the model and how soon training converges.

Edge check (always on): if a refined estimate lands within ``edge`` (5%) of a
side of its box that is not the model's own bound, the box probably missed the
truth; that side is extended by one box width and the round is redone (at most
``max_retries`` times).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backend import Timer, derive_seed


@dataclass
class Refinement:
    """Result of :func:`refine`.

    * ``estimate``: the last round's estimate (a Series by parameter);
    * ``rounds``: one row per round × parameter: estimate, the box (lower, upper),
      seconds the round took, how often the edge check widened the box, and
      whether the round's network was warm-started (``warm``);
    * ``estimator``: the last round's :class:`~simlearn.Estimator` (e.g. for its
      bootstrap standard errors).
    """

    estimate: pd.Series
    rounds: pd.DataFrame
    estimator: object

    def table(self):
        """Estimates by round, with the last round's box."""
        wide = self.rounds.pivot(index="parameter", columns="round", values="estimate")
        wide.columns = [f"round {r}" for r in wide.columns]
        last = self.rounds[self.rounds["round"] == self.rounds["round"].max()].set_index("parameter")
        return wide.join(last[["lower", "upper"]]).loc[self.estimate.index]

    def __repr__(self):
        return f"Refinement\n{self.table().round(4).to_string()}"


def box_around(est, point, box="bootstrap", *, width=4.0, inflate=1.5, level=0.99, B=200, min_width=0.005,
               seed=0, n_jobs="auto"):
    """The refinement box around ``point`` (an estimate of ``est``), clipped to the
    model's prior. ``min_width`` (share of the prior range) keeps it from collapsing."""
    model = est.model
    if box == "rmse":
        if not np.isfinite(est.val_rmse_).all():
            raise ValueError("box='rmse' needs the validation RMSE: fit with val_frac > 0")
        centre, half = point, width * est.val_rmse_.to_numpy()
    elif box == "bootstrap":
        error = est._bootstrap_points(point[None], B, seed, n_jobs)[0] - point       # [B, p]
        q_lo, q_hi = np.quantile(error, [(1 - level) / 2, (1 + level) / 2], axis=0)
        lo, hi = point - q_hi, point - q_lo                                           # basic interval
        centre, half = (lo + hi) / 2, inflate * (hi - lo) / 2
    else:
        raise ValueError("box must be 'bootstrap' or 'rmse'")
    half = np.maximum(half, min_width * model.width)
    return np.maximum(centre - half, model.lower), np.minimum(centre + half, model.upper)


def refine(est, inputs, rounds=2, box="bootstrap", *, width=4.0, inflate=1.5, level=0.99, B=200, L=None,
           edge=0.05, max_retries=2, warm_start=True, seed=0, n_jobs="auto"):
    """Refine the estimate of one dataset by ``rounds − 1`` extra training rounds.

    ``inputs`` is the dataset's raw learner input (its moment vector, or its
    units for the set network); :meth:`Estimator.refine` takes the data directly.
    Each extra round simulates ``L`` pairs (default: as many as round 1) in the
    box and trains the same learner with the same hyperparameters, starting
    from the previous round's network if ``warm_start`` (``nn`` and ``setnet``).
    """
    from .estimator import Estimator

    model, names = est.model, est.model.param_names
    point = est._point(est._X(inputs))[0]
    rows = [_rows(1, names, point, est.lower_, est.upper_, 0.0, 0, False)]
    current, L = est, L or est.n_train_
    for r in range(2, rounds + 1):
        with Timer() as timer:
            lower, upper = box_around(current, point, box, width=width, inflate=inflate, level=level, B=B,
                                      seed=derive_seed(seed, r), n_jobs=n_jobs)
            for widened in range(max_retries + 1):
                nxt = Estimator(model, est.learner, est.params_, folds=est.folds, clip=True,
                                seed=derive_seed(seed, r, widened) % 2 ** 31, device=est.device,
                                val_frac=est.val_frac, box=(lower, upper),
                                design=getattr(est, "design", "random")).fit(
                                    L, n_jobs=n_jobs, init_from=current if warm_start else None)
                new = nxt._point(nxt._X(inputs))[0]
                unit = (new - lower) / (upper - lower)
                low = (unit < edge) & (lower > model.lower + 1e-12)
                high = (unit > 1 - edge) & (upper < model.upper - 1e-12)
                if not (low.any() or high.any()) or widened == max_retries:
                    break
                span = upper - lower                      # the box probably missed: extend that side
                lower = np.where(low, np.maximum(model.lower, lower - span), lower)
                upper = np.where(high, np.minimum(model.upper, upper + span), upper)
        point, current = new, nxt
        rows.append(_rows(r, names, point, lower, upper, timer.seconds, widened,
                          bool(getattr(nxt.learner_, "warm_started_", False))))
    return Refinement(pd.Series(point, index=names, name="estimate"), pd.concat(rows, ignore_index=True), current)


def _rows(r, names, point, lower, upper, seconds, widened, warm):
    return pd.DataFrame({"round": r, "parameter": names, "estimate": point, "lower": lower, "upper": upper,
                         "seconds": seconds, "widened": widened, "warm": warm})
