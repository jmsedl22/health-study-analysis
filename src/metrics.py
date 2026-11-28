"""
Calculations and validations of data.
"""

from typing import cast

import numpy as np
import pandas as pd
from scipy import stats

MEASUREMENTS = {
    "age": ("Ålder", "år"),
    "weight": ("Vikt", "kg"),
    "height": ("Längd", "cm"),
    "systolic_bp": ("Systoliskt blodtryck", "mmHg"),
    "cholesterol": ("Kolesterol", "mmol/L"),
}


def validate_participants(df: pd.DataFrame) -> None:
    """
    Checks the participant IDs, measurements and categories after import.
    """

    if df.empty:
        raise ValueError("Filen innehåller inga deltagare.")
    if not df["id"].is_unique:
        raise ValueError("Varje rad måste ha ett unikt ID.")

    categories = {
        "sex": {"F", "M"},
        "smoker": {"Yes", "No"},
        "disease": {0, 1}
    }

    for column, allowed in categories.items():
        if not set(df[column].dropna()).issubset(allowed):
            raise ValueError(f"Otillåtet kategorivärde i {column}.")


def descriptive_summary(
    df: pd.DataFrame, measurements: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """
    Summarizes each measurement using its label and unit.
    """

    summary = df[list(measurements)].agg(
        ["count", "mean", "median", "min", "max"]
    ).T
    summary.columns = ["Antal", "Medelvärde", "Median", "Min", "Max"]
    summary["Antal"] = summary["Antal"].astype(int)
    summary.insert(0, "Enhet", [unit for _, unit in measurements.values()])
    summary.index = pd.Index(
        [name for name, _ in measurements.values()], name="Mått"
    )

    return summary


def welch_greater(smokers, nonsmokers):
    """
    Tests for higher mean pressure in smokers.
    """

    return stats.ttest_ind(
        smokers,
        nonsmokers,
        equal_var=False,
        alternative="greater",
        axis=-1,
        nan_policy="raise",
    )


def disease_prevalence(
    df: pd.DataFrame, disease_seed: int = 45
) -> pd.DataFrame:
    """
    Compares observed prevalence with 1000 independent simulated outcomes.
    """

    disease = df["disease"].dropna().to_numpy()
    observed_share = disease.mean()
    disease_rng = np.random.default_rng(disease_seed)
    simulated_disease = disease_rng.binomial(n=1, p=observed_share, size=1_000)
    simulated_share = simulated_disease.mean()

    prevalence = pd.DataFrame(
        {
            "Antal personer": [len(disease), len(simulated_disease)],
            "Antal med sjukdom": [
                int(disease.sum()), int(simulated_disease.sum())
            ],
            "Andel (%)": [100 * observed_share, 100 * simulated_share],
        },
        index=["Observerat", "Simulerat"],
    )

    return prevalence


def pressure_intervals(
    bp: np.ndarray, confidence: float = 0.95, bootstrap_seed: int = 46
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Estimates mean pressure and compares normal and percentile bootstrap
    intervals.
    """

    bp_mean = bp.mean()
    bp_sd = bp.std(ddof=1)
    bp_se = bp_sd / np.sqrt(bp.size)
    tail = (1 - confidence) / 2
    quantiles = [tail, 1 - tail]
    normal_ci = bp_mean + stats.norm.ppf(quantiles) * bp_se

    bootstrap_rng = np.random.default_rng(bootstrap_seed)
    bootstrap_repetitions = 10_000
    bootstrap_means = np.array([
        bootstrap_rng.choice(bp, size=bp.size, replace=True).mean()
        for _ in range(bootstrap_repetitions)
    ])
    bootstrap_ci = np.quantile(bootstrap_means, quantiles)

    intervals = pd.DataFrame(
        [normal_ci, bootstrap_ci],
        index=["Normalapproximation", "Percentilbootstrap"],
        columns=["Nedre gräns (mmHg)", "Övre gräns (mmHg)"],
    )
    intervals.insert(0, "Medelvärde (mmHg)", bp_mean)
    intervals["Bredd (mmHg)"] = (
        intervals["Övre gräns (mmHg)"] - intervals["Nedre gräns (mmHg)"]
    )

    sample_summary = pd.DataFrame({
        "Antal": [bp.size],
        "Standardavvikelse (mmHg)": [bp_sd],
        "Standardfel (mmHg)": [bp_se],
    })

    return sample_summary, intervals


def smoking_pressure_groups(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns blood pressures for smokers and nonsmokers.
    """

    smokers_bp = (
        df.loc[df["smoker"].eq("Yes"), "systolic_bp"].dropna().to_numpy()
    )
    nonsmokers_bp = (
        df.loc[df["smoker"].eq("No"), "systolic_bp"].dropna().to_numpy()
    )

    return smokers_bp, nonsmokers_bp


def smoke_test(
    bp_groups: tuple[np.ndarray, np.ndarray], alpha: float = 0.05
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Summarizes both groups and tests for a higher mean pressure in smokers.
    """

    smokers_bp, nonsmokers_bp = bp_groups
    group_names = ["Rökare", "Icke-rökare"]
    group_means = [sample.mean() for sample in bp_groups]
    group_sds = [sample.std(ddof=1) for sample in bp_groups]

    group_summary = pd.DataFrame(
        {
            "Antal": [sample.size for sample in bp_groups],
            "Medelvärde (mmHg)": group_means,
            "Standardavvikelse (mmHg)": group_sds,
        },
        index=group_names,
    )
    statistic, pvalue = welch_greater(smokers_bp, nonsmokers_bp)
    mean_difference = group_means[0] - group_means[1]

    test_summary = pd.DataFrame({
        "Skillnad i medelvärde (mmHg)": [mean_difference],
        "t-värde": [statistic],
        "p-värde (ensidigt)": [pvalue],
        "Signifikansnivå": [alpha],
    })

    return group_summary, test_summary


def simulate_power(
    bp_groups: tuple[np.ndarray, np.ndarray],
    alpha: float = 0.05,
    power_seed: int = 47,
) -> pd.DataFrame:
    """
    Simulates Welch rejection rates under the null hypothesis.
    """

    smokers_bp, nonsmokers_bp = bp_groups
    group_sds = [sample.std(ddof=1) for sample in bp_groups]
    power_rng = np.random.default_rng(power_seed)
    power_repetitions = 5_000
    scenarios = [0, 2, 5, 10]
    baseline = nonsmokers_bp.mean()
    power_rows = []

    for delta in scenarios:
        simulated_smokers = power_rng.normal(
            baseline + delta,
            group_sds[0],
            size=(power_repetitions, smokers_bp.size)
        )
        simulated_nonsmokers = power_rng.normal(
            baseline,
            group_sds[1],
            size=(power_repetitions, nonsmokers_bp.size)
        )
        _, pvalues = welch_greater(simulated_smokers, simulated_nonsmokers)
        rejections = int(np.count_nonzero(cast(np.ndarray, pvalues) < alpha))
        rate = rejections / power_repetitions
        mc_se = np.sqrt(rate * (1 - rate) / power_repetitions)
        power_rows.append((rejections, 100 * rate, 100 * mc_se))

    power_table = pd.DataFrame(
        power_rows,
        index=pd.Index(scenarios, name="Simulerad skillnad (mmHg)"),
        columns=[
            "Antal förkastanden",
            "Andel förkastanden (%)",
            "Monte Carlo-SE (procentenheter)"
        ],
    )
    power_table.insert(0, "Antal studier", power_repetitions)

    return power_table
