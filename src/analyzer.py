"""
Coordinator/Interface class file.
"""

from pathlib import Path
from typing import Self

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from pandas.io.formats.style import Styler

from . import io, metrics, viz
from .tables import report_table


class HealthAnalyzer:
    """
    Coordinator class for the descriptive and regression analyses.
    """

    def __init__(self, data: pd.DataFrame) -> None:
        """
        Constructor. Sets the study data set.
        """

        self.data = data

    @classmethod
    def from_csv(cls, path: str | Path = io.DEFAULT_DATA_PATH) -> Self:
        """
        Loads and validates the health study data once for the entire report.
        """

        records = io.import_health_study_dataset(path)
        data = pd.DataFrame(records).replace("", pd.NA)
        metrics.validate_participants(data)

        return cls(data)

    def summary(self, measurements: dict[str, tuple[str, str]]) -> pd.DataFrame:
        """
        Returns descriptive statistics.
        """

        return metrics.descriptive_summary(self.data, measurements)

    def missing_values_table(self) -> Styler:
        """
        Shows the number of missing values in each input column.
        """

        missing = self.data.isna().sum().rename("Saknade värden").to_frame()

        return report_table(missing, decimals=0)

    def summary_table(self) -> Styler:
        """
        Shows descriptive statistics for the study based on the measurements.
        """

        return report_table(self.summary(metrics.MEASUREMENTS), decimals=2)

    def plot_blood_pressure(self) -> Figure:
        """
        Shows the distribution of systolic blood pressure.
        """

        return viz.plot_blood_pressure(self.data)

    def plot_weight_by_sex(self) -> Figure:
        """
        Shows the weight distributions by sex.
        """

        return viz.plot_weight_by_sex(self.data)

    def plot_smoking_shares(self) -> Figure:
        """
        Shows how many participants are in each group.
        """

        return viz.plot_smoking_shares(self.data)

    def prevalence_table(self) -> Styler:
        """
        Compares observed and simulated disease prevalence.
        """

        return report_table(metrics.disease_prevalence(self.data), decimals=3)

    def pressure_interval_tables(self) -> tuple[Styler, Styler]:
        """
        Shows the sample statistics and both intervals for mean pressure.
        """

        pressure = self.data["systolic_bp"].dropna().to_numpy()
        sample, intervals = metrics.pressure_intervals(pressure)

        return (
            report_table(sample, decimals=3),
            report_table(intervals, decimals=3),
        )

    def plot_pressure_by_smoking(self) -> Figure:
        """
        Shows the two smoking groups on a common blood-pressure scale.
        """

        pressure = self.data["systolic_bp"].dropna().to_numpy()

        return viz.plot_pressure_by_smoking(
            pressure, metrics.smoking_pressure_groups(self.data)
        )

    def smoking_test_tables(self) -> tuple[Styler, Styler]:
        """
        Shows the groups and the result of the one-sided Welch test.
        """

        groups, test = metrics.smoke_test(
            metrics.smoking_pressure_groups(self.data)
        )

        return report_table(groups, decimals=3), report_table(test, decimals=4)

    def power_results(self) -> tuple[Styler, Figure]:
        """
        Shows the table and chart from one power simulation.
        """

        power = metrics.simulate_power(
            metrics.smoking_pressure_groups(self.data)
        )

        return report_table(power, decimals=3), viz.plot_power(power)

    def plot_exploratory_findings(self) -> Figure:
        """
        Shows exploratory findings on the study data.
        """

        return viz.plot_exploratory_findings(self.data)

    def plot_smoking_comparison(self) -> Figure:
        """
        Shows crude and adjusted differences with intervals.
        """

        figure = viz.plot_smoking_comparison(self.smoking_comparison(seed=48))
        plt.close(figure)

        return figure

    def smoking_comparison(
        self, *, seed: int, repetitions: int = 5_000
    ) -> pd.DataFrame:
        """
        Compares groups before and after adjustment for age and weight.
        """

        return metrics.smoking_comparison(
            self.data, seed=seed, repetitions=repetitions
        )
