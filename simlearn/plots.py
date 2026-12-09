"""Standard figures from a :class:`~simlearn.evaluate.Report`. Every function
returns the matplotlib Axes; pass ``ax=`` to draw into an existing figure."""

import matplotlib.pyplot as plt
import numpy as np


def _ax(ax):
    return ax if ax is not None else plt.subplots(figsize=(6, 4))[1]


def _series(metrics):
    # A line per learner (and per moment set when several were compared).
    keys = ["learner", "model"] if metrics["model"].nunique() > 1 else ["learner"]
    return metrics.groupby(keys, sort=False)


def learning_curve(report, metric="nrmse", parameter="average", ax=None):
    """Accuracy against the number of training simulations L (log-log), with
    the benchmark as a dashed line."""
    ax = _ax(ax)
    rows = report.metrics[report.metrics["parameter"] == parameter]
    for key, group in _series(rows):
        group = group.sort_values("L")
        ax.plot(group["L"], group[metric], "o-", label=" | ".join(np.atleast_1d(key).astype(str)))
    if rows["rmse_ratio"].notna().any():
        bench = (rows[metric] / rows["rmse_ratio"]).median()
        ax.axhline(bench, ls="--", color="gray", label="benchmark")
    ax.set(xscale="log", yscale="log", xlabel="training simulations L", ylabel=metric, title=parameter)
    ax.legend()
    return ax


def time_accuracy(report, metric="nrmse", parameter="average", ax=None):
    """Accuracy against total one-off cost (simulate + tune + train seconds)."""
    ax = _ax(ax)
    rows = report.metrics[report.metrics["parameter"] == parameter].merge(
        report.timings[["estimator", "simulate", "tune", "train"]], on="estimator")
    rows["seconds"] = rows[["simulate", "tune", "train"]].sum(axis=1)
    for key, group in _series(rows):
        group = group.sort_values("seconds")
        ax.plot(group["seconds"], group[metric], "o-", label=" | ".join(np.atleast_1d(key).astype(str)))
    ax.set(xscale="log", yscale="log", xlabel="simulation + training seconds", ylabel=metric, title=parameter)
    ax.legend()
    return ax


def heatmap(report, metric="nrmse", rows="model", columns="learner", L=None, parameter="average", ax=None):
    """Metric by (model × learner) at one training budget (default: the largest)."""
    ax = _ax(ax)
    data = report.metrics[report.metrics["parameter"] == parameter]
    data = data[data["L"] == (L or data["L"].max())]
    table = data.pivot_table(index=rows, columns=columns, values=metric)
    image = ax.imshow(table.to_numpy(), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    for (i, j), value in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="white", fontsize=8)
    ax.figure.colorbar(image, ax=ax, label=metric)
    return ax


def estimates(report, parameter, bins=30, ax=None):
    """Histogram of estimates at a fixed truth (Monte Carlo), benchmark(s) included."""
    ax = _ax(ax)
    rows = report.predictions[report.predictions["parameter"] == parameter]
    edges = np.histogram_bin_edges(np.r_[rows["estimate"], rows["benchmark"].dropna()], bins)
    for label, group in rows.groupby("estimator", sort=False):
        ax.hist(group["estimate"], edges, histtype="step", lw=1.5, label=label)
    # One benchmark per model: e.g. GMM differs between moment sets.
    bench = rows.dropna(subset=["benchmark"]).drop_duplicates(["model", "dataset"])
    for model, group in bench.groupby("model", sort=False):
        name = "benchmark" if bench["model"].nunique() == 1 else f"benchmark | {model}"
        ax.hist(group["benchmark"], edges, histtype="step", ls="--", lw=1.5, label=name)
    ax.axvline(rows["truth"].iloc[0], color="black", ls=":", label="truth")
    ax.set(xlabel=parameter, ylabel="datasets")
    ax.legend()
    return ax


def predicted_vs_true(report, parameter, ax=None):
    """Scatter of estimates against the true parameters of a test set."""
    ax = _ax(ax)
    rows = report.predictions[report.predictions["parameter"] == parameter]
    for label, group in rows.groupby("estimator", sort=False):
        ax.scatter(group["truth"], group["estimate"], s=6, alpha=0.5, label=label)
    lo, hi = rows["truth"].min(), rows["truth"].max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(xlabel=f"true {parameter}", ylabel=f"estimated {parameter}")
    ax.legend(markerscale=3)
    return ax


def coverage(report, ax=None):
    """Empirical coverage of the intervals per parameter, against the nominal level."""
    ax = _ax(ax)
    data = report.metrics[report.metrics["parameter"] != "average"]
    table = data.pivot_table(index="parameter", columns="estimator", values="coverage", sort=False)
    table.plot.bar(ax=ax, rot=0)
    ax.axhline(report.config.get("level", 0.95), color="gray", ls="--")
    ax.set(ylim=(0, 1.05), ylabel="coverage")
    return ax


def refinement(report, ax=None):
    """Average nRMSE by refinement round, one line per estimator (from
    ``evaluate(..., refine=True)``)."""
    ax = _ax(ax)
    table = report.refinement_table().reset_index()
    for label, group in table.groupby("estimator", sort=False):
        ax.plot(group["round"], group["nrmse"], "o-", label=label)
    ax.set(xlabel="round", ylabel="nrmse", xticks=sorted(table["round"].unique()))
    ax.legend()
    return ax


def loss_curve(estimator, ax=None):
    """Training and validation loss of a neural-network learner."""
    ax = _ax(ax)
    for name, values in getattr(estimator.learner_, "history", {}).items():
        if values:
            ax.plot(values, label=name)
    ax.set(xlabel="epoch", ylabel="loss", yscale="log")
    ax.legend()
    return ax
