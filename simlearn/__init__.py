"""simlearn: simulation-based learned estimation of structural models.

Draw parameters from a prior box, simulate datasets, summarize them by moments
(or let a set network learn its own), and train any regressor to map them back
to parameters (Wei & Jiang, 2025).

>>> import simlearn as sl
>>> from simlearn.models import Probit
>>> model = Probit(n=500)                                    # doctest: +SKIP
>>> est = sl.Estimator(model, "nn").fit(L=20_000)            # doctest: +SKIP
>>> est.summary(model.sample_data(seed=1))                   # doctest: +SKIP
"""

from . import plots
from ._version import __version__
from .backend import RNG, get_device
from .benchmarks import prior_mean, smm
from .estimator import Estimator
from .evaluate import Report, compare, evaluate, permutation_importance
from .learners import LEARNERS, SklearnLearner, register
from .model import Model, Simulations
from .moments import MomentBuilder
from .refine import Refinement, refine
from .tuning import tune

__all__ = ["Estimator", "LEARNERS", "Model", "MomentBuilder", "RNG", "Refinement", "Report", "Simulations",
           "SklearnLearner", "__version__", "compare", "evaluate", "get_device", "permutation_importance", "plots",
           "prior_mean", "refine", "register", "smm", "tune"]
