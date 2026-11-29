"""
Visualizations/Graphs.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

# Colours:
blue = "#276487"
teal = "#147D73"
ochre = "#AC6327"

reference_line = "#66788A"
label_colour = "#243649"

# Plot style:
STYLE: dict[Any, object] = {
    "figure.dpi": 120,
    "figure.figsize": (7.2, 3.7),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.labelcolor": label_colour,
    "grid.alpha": 0.24,
    "axes.axisbelow": True,
}


@contextmanager
def plot_style() -> Generator[None, None, None]:
    """
    Applies the plot style temporarily.
    """

    with plt.rc_context():
        plt.rcParams.update(STYLE)
        yield


@plot_style()
def plot_smoking_comparison(comparison: pd.DataFrame) -> Figure:
    """
    Plot smoking-group differences and the 95% intervals on one mmHg scale.
    """

    fig, ax = plt.subplots(figsize=(8, 3.1), layout="constrained")
    ax.axvline(0, color=reference_line, linestyle="--", linewidth=1)
    rows = comparison[["lower", "upper", "estimate"]].itertuples(
        index=False,
        name=None,
    )

    for y, ((lower, upper, estimate), colour) in enumerate(
        zip(rows, [blue, teal])
    ):
        ax.hlines(y, lower, upper, color=colour, linewidth=2)
        ax.plot([lower, upper], [y, y], "|", color=colour, markersize=9)
        ax.plot(estimate, y, "o", color=colour, markersize=8)
        label = f"{estimate:+.2f}".replace(".", ",").replace("-", "−")
        ax.annotate(
            label,
            (estimate, y),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=colour,
            fontweight="bold",
        )

    ax.set(
        title=(
            "Medelskillnad med 95 % bootstrapintervall "
            f"(n = {comparison['n'].iat[0]})"
        ),
        xlabel="Systoliskt blodtryck, rökare minus icke-rökare (mmHg)",
        yticks=range(len(comparison)),
        yticklabels=comparison.index,
        ylim=(len(comparison) - 0.5, -0.6),
    )
    ax.grid(axis="x", alpha=0.2)

    return fig


@plot_style()
def plot_blood_pressure(df: pd.DataFrame) -> Figure:
    """
    Show the distribution of systolic pressure and its sample mean.
    """

    bp = df["systolic_bp"].dropna().to_numpy()
    bp_mean = bp.mean()
    bp_bins = np.histogram_bin_edges(bp, bins="auto")

    fig, ax = plt.subplots(layout="constrained")
    ax.hist(bp, bins=bp_bins.tolist(), color=blue, edgecolor="white")
    ax.axvline(
        bp_mean, color=ochre, linestyle="--", linewidth=2, label="Medelvärde"
    )
    ax.set(
        title="Fördelning av systoliskt blodtryck",
        xlabel="Systoliskt blodtryck (mmHg)",
        ylabel="Antal deltagare",
    )
    ax.grid(axis="y")
    ax.legend(frameon=False)
    plt.close(fig)

    return fig


@plot_style()
def plot_weight_by_sex(df: pd.DataFrame) -> Figure:
    """
    Compare the weight distributions of the two recorded sex groups.
    """

    weight_groups = [
        df.loc[df["sex"].eq(category), "weight"].dropna()
        for category in ("F", "M")
    ]

    fig, ax = plt.subplots(layout="constrained")
    ax.boxplot(
        weight_groups,
        tick_labels=["Kvinnor (F)", "Män (M)"],
        widths=0.45,
        patch_artist=True,
        boxprops={"facecolor": "#DAEAF3", "edgecolor": blue},
        medianprops={"color": blue, "linewidth": 2},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.55},
    )
    ax.set(title="Viktfördelning efter kön", xlabel="Kön", ylabel="Vikt (kg)")
    ax.grid(axis="y")
    plt.close(fig)

    return fig


@plot_style()
def plot_smoking_shares(df: pd.DataFrame) -> Figure:
    """
    Show participant counts and shares.
    """

    smoking_counts = (
        df["smoker"].value_counts().reindex(["No", "Yes"], fill_value=0)
    )
    smoking_shares = smoking_counts / smoking_counts.sum()
    labels = [
        f"{share:.1%} ({count})".replace(".", ",")
        for share, count in zip(smoking_shares, smoking_counts)
    ]

    fig, ax = plt.subplots(layout="constrained")
    bars = ax.bar(
        ["Icke-rökare", "Rökare"], smoking_shares, color=[blue, teal], width=0.5
    )
    ax.bar_label(bars, labels=labels, padding=5)
    ax.set(
        title="Andel deltagare efter rökstatus",
        ylabel="Andel deltagare",
        ylim=(0, 1),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y")
    plt.close(fig)

    return fig


@plot_style()
def plot_pressure_by_smoking(
    bp: np.ndarray, bp_groups: tuple[np.ndarray, np.ndarray]
) -> Figure:
    """
    Compares pressure distributions.
    """

    bp_bins = np.histogram_bin_edges(bp, bins="auto")
    group_names = ["Rökare", "Icke-rökare"]
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(8.8, 3.2), layout="constrained"
    )

    for ax, sample, name, colour in zip(
        axes, bp_groups, group_names, [teal, blue]
    ):
        ax.hist(
            sample, bins=bp_bins, density=True, color=colour, edgecolor="white"
        )
        ax.set(
            title=f"{name} (n={sample.size})",
            xlabel="Systoliskt blodtryck (mmHg)",
        )
        ax.grid(axis="y")
    axes[0].set_ylabel("Täthet (1/mmHg)")
    plt.close(fig)

    return fig


@plot_style()
def plot_exploratory_findings(df: pd.DataFrame) -> Figure:
    """
    Shows cholesterol–pressure correlation, and disease by smoking.
    """

    fig, (corr, prev) = plt.subplots(
        1, 2, figsize=(9, 3.5), layout="constrained"
    )
    _plot_cholesterol_pressure(corr, df)
    _plot_disease_by_smoking(prev, df)
    plt.close(fig)

    return fig


def _plot_cholesterol_pressure(ax: Axes, df: pd.DataFrame) -> None:
    """
    Helper: Compare correlations before and after adjustment for age and weight.
    """
    sample = df[["cholesterol", "systolic_bp", "age", "weight"]].dropna()
    values = np.asarray(sample[["cholesterol", "systolic_bp"]], dtype=float)
    design = np.column_stack((np.ones(len(sample)), sample[["age", "weight"]]))
    residuals = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    correlations = [
        np.corrcoef(pair[:, 0], pair[:, 1])[0, 1]
        for pair in (values, residuals)
    ]

    bars = ax.bar(
        ["Ojusterad", "Justerad för\nålder och vikt"], correlations, color=blue
    )
    ax.bar_label(
        bars, labels=[f"{r:.2f}".replace(".", ",") for r in correlations]
    )
    ax.axhline(0, color=reference_line, linewidth=1)
    ax.set(
        title="Kolesterol och systoliskt blodtryck",
        ylabel="Pearsons r",
        ylim=(-1, 1),
    )


def _plot_disease_by_smoking(ax: Axes, df: pd.DataFrame) -> None:
    """
    Helper: Show the observed disease prevalence within each smoking group.
    """

    groups = (
        df.groupby("smoker")["disease"]
        .agg(["sum", "count", "mean"])
        .reindex(["No", "Yes"])
    )
    bars = ax.bar(
        ["Icke-rökare", "Rökare"], groups["mean"], color=[blue, teal]
    )
    labels = [
        f"{rate:.1%} ({cases}/{n})".replace(".", ",")
        for cases, n, rate in groups.itertuples(index=False, name=None)
    ]
    ax.bar_label(bars, labels=labels, padding=3)
    ax.set(
        title="Registrerad sjukdom efter rökstatus", ylabel="Andel med sjukdom"
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.margins(y=0.2)


@plot_style()
def plot_power(power_table: pd.DataFrame, alpha: float = 0.05) -> Figure:
    """
    Plots the simulated rejection rates and the nominal significance level.
    """

    scenarios = power_table.index
    rejection_rates = power_table["Andel förkastanden (%)"] / 100
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(
        scenarios[1:],
        rejection_rates.iloc[1:],
        "o-",
        color=blue,
        label="Simulerad styrka",
    )
    ax.scatter(
        0,
        rejection_rates.loc[0],
        color=ochre,
        zorder=3,
        label="Förkastanden vid nollskillnad",
    )
    alpha_label = f"Signifikansnivå {100 * alpha:g} %".replace(".", ",")
    ax.axhline(alpha, color=reference_line, linestyle="--", label=alpha_label)
    ax.set(
        title="Welch-testet, förkastanden av nollhypotesen",
        xlabel="Antagen skillnad (mmHg)",
        ylabel="Andel test som förkastar nollhypotesen",
        xticks=scenarios,
        yticks=np.linspace(0, 1, 6),
        ylim=(-0.025, 1.055)
    )
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.grid(axis="y")
    ax.legend(loc="center right", frameon=False)
    plt.close(fig)

    return fig
