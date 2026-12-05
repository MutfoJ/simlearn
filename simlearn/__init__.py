"""simlearn: simulation-based learned estimation of structural models.

Draw parameters from a prior box, simulate datasets, summarize them by moments,
and train any regressor to map moments to parameters (Wei & Jiang, 2025).

>>> import simlearn as sl
>>> from simlearn.models import Probit
>>> model = Probit(n=500)                                    # doctest: +SKIP
>>> est = sl.Estimator(model, "nn").fit(L=20_000)            # doctest: +SKIP
>>> est.summary(model.sample_data(seed=1))                   # doctest: +SKIP
"""

from . import plots
from .backend import RNG, get_device
from .benchmarks import prior_mean, smm
from .estimator import Estimator
from .evaluate import Report, compare, evaluate, permutation_importance
from .learners import LEARNERS, SklearnLearner, register
from .model import Model, Simulations
from .moments import MomentBuilder
from .tuning import tune

__version__ = "0.3.1"
__all__ = ["Estimator", "LEARNERS", "Model", "MomentBuilder", "RNG", "Report", "Simulations",
           "SklearnLearner", "compare", "evaluate", "get_device", "permutation_importance", "plots",
           "prior_mean", "register", "smm", "tune"]
