import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
TICKETS_PATH = ROOT / "data" / "clean" / "tickets.csv"
AGENTS_PATH = ROOT / "data" / "agents.csv"
OUTPUT_DIR = ROOT / "outputs"
EXPECTED_CLOSED_TICKETS = 3492
ALPHA = 0.05


def main() -> None:
    tickets = pd.read_csv(TICKETS_PATH)
    closed_tickets = tickets.loc[tickets["resolution_hours"].notna()].copy()
    closed_tickets["resolution_hours"] = pd.to_numeric(
        closed_tickets["resolution_hours"], errors="raise"
    )
    resolution_hours = closed_tickets["resolution_hours"]

    if len(resolution_hours) != EXPECTED_CLOSED_TICKETS:
        raise ValueError(
            f"Expected {EXPECTED_CLOSED_TICKETS} closed tickets, "
            f"found {len(resolution_hours)}"
        )

    q1 = resolution_hours.quantile(0.25)
    median = resolution_hours.median()
    q3 = resolution_hours.quantile(0.75)
    iqr = q3 - q1
    mean = resolution_hours.mean()
    std_population = resolution_hours.std(ddof=0)

    descriptives = pd.DataFrame(
        [
            ("n", len(resolution_hours)),
            ("mean", mean),
            ("median", median),
            ("std_sample", resolution_hours.std(ddof=1)),
            ("std_population", std_population),
            ("skew", resolution_hours.skew()),
            ("q1", q1),
            ("q3", q3),
        ],
        columns=["metric", "value"],
    )

    outliers = [
        {
            "method": "IQR",
            "parameter": multiplier,
            "count": int((resolution_hours > q3 + multiplier * iqr).sum()),
        }
        for multiplier in (1.0, 1.5, 3.0)
    ]
    z_scores = (resolution_hours - mean).abs() / std_population
    outliers.append(
        {
            "method": "z-score",
            "parameter": 3,
            "count": int((z_scores > 3).sum()),
        }
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    descriptives.to_csv(OUTPUT_DIR / "descriptives.csv", index=False)
    pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv(
        OUTPUT_DIR / "outliers.csv", index=False
    )

    population_mean = resolution_hours.mean()
    population_city_share = closed_tickets["city"].value_counts(normalize=True)
    samples = {
        "srs": closed_tickets.sample(400, random_state=7),
        "stratified": closed_tickets.groupby(
            "city", group_keys=False
        ).sample(frac=400 / len(closed_tickets), random_state=7),
        "convenience": closed_tickets.sort_values(
            ["city", "ticket_id"]
        ).head(400),
    }
    sampling_rows = []
    for method, sample in samples.items():
        sample_city_share = sample["city"].value_counts(normalize=True)
        city_tvd = (
            population_city_share.sub(sample_city_share, fill_value=0)
            .abs()
            .sum()
            / 2
        )
        sampling_rows.append(
            {
                "method": method,
                "n": len(sample),
                "mean_error": abs(sample["resolution_hours"].mean() - population_mean),
                "city_tvd": city_tvd,
            }
        )
    sampling = pd.DataFrame(
        sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]
    )
    sampling.to_csv(OUTPUT_DIR / "sampling.csv", index=False)

    values = resolution_hours.to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array(
        [rng.choice(values, size=50, replace=True).mean() for _ in range(500)]
    )
    empirical_sd = sample_means.std(ddof=1).item()
    theoretical_se = (std_population / np.sqrt(50)).item()
    clt = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": theoretical_se,
        "ratio": empirical_sd / theoretical_se,
        "skew_of_means": pd.Series(sample_means).skew(),
        "skew_of_population": resolution_hours.skew(),
    }
    (OUTPUT_DIR / "clt.json").write_text(
        json.dumps(clt, indent=2) + "\n", encoding="utf-8"
    )

    values = resolution_hours.to_numpy(dtype=float)
    n = len(values)
    t1_statistic = np.mean(values - 24) / (np.std(values, ddof=1) / np.sqrt(n))
    t1_df = n - 1
    t1_p_value = 2 * stats.t.sf(abs(t1_statistic), df=t1_df)

    closed_tickets["created_at"] = pd.to_datetime(
        closed_tickets["created_at"], errors="raise"
    )
    weekdays = closed_tickets.loc[
        closed_tickets["created_at"].dt.day_of_week < 5, "resolution_hours"
    ].to_numpy(dtype=float)
    weekends = closed_tickets.loc[
        closed_tickets["created_at"].dt.day_of_week >= 5, "resolution_hours"
    ].to_numpy(dtype=float)
    t2_df = len(weekdays) + len(weekends) - 2
    t2_statistic = (np.mean(weekdays) - np.mean(weekends)) / np.sqrt(
        np.var(weekdays, ddof=1) / len(weekdays)
        + np.var(weekends, ddof=1) / len(weekends)
    )
    t2_p_value = 2 * stats.t.sf(abs(t2_statistic), df=t2_df)

    agents = pd.read_csv(AGENTS_PATH)
    hours_before = pd.to_numeric(agents["hours_before"], errors="raise").to_numpy(
        dtype=float
    )
    hours_after = pd.to_numeric(agents["hours_after"], errors="raise").to_numpy(
        dtype=float
    )
    agent_differences = hours_before - hours_after
    t3_df = len(agent_differences) - 1
    t3_statistic = np.mean(agent_differences) / (
        np.std(agent_differences, ddof=1) / np.sqrt(len(agent_differences))
    )
    t3_p_value = 2 * stats.t.sf(abs(t3_statistic), df=t3_df)

    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    metro_groups = [
        closed_tickets.loc[
            closed_tickets["city"] == city, "resolution_hours"
        ].to_numpy(dtype=float)
        for city in metro_cities
    ]
    t4_statistic, t4_p_value = stats.f_oneway(*metro_groups)
    t4_df = len(metro_groups) - 1

    metro_tickets = closed_tickets.loc[closed_tickets["city"].isin(metro_cities)]
    city_channel_counts = pd.crosstab(
        metro_tickets["city"], metro_tickets["channel"]
    )
    t5_statistic, t5_p_value, t5_df, _ = stats.chi2_contingency(
        city_channel_counts, correction=False
    )

    hypothesis_rows = [
        {
            "test_id": "T1",
            "description": "Two-sided one-sample t-test: mean resolution time = 24 hours",
            "statistic": t1_statistic,
            "df": t1_df,
            "p_value": t1_p_value,
        },
        {
            "test_id": "T2",
            "description": "Two-sided weekday vs weekend mean resolution time t-test",
            "statistic": t2_statistic,
            "df": t2_df,
            "p_value": t2_p_value,
        },
        {
            "test_id": "T3",
            "description": "Two-sided paired t-test of agent hours_before - hours_after",
            "statistic": t3_statistic,
            "df": t3_df,
            "p_value": t3_p_value,
        },
        {
            "test_id": "T4",
            "description": "One-way ANOVA of resolution time across four metro cities",
            "statistic": t4_statistic,
            "df": t4_df,
            "p_value": t4_p_value,
        },
        {
            "test_id": "T5",
            "description": "Chi-square test of metro city and ticket channel independence",
            "statistic": t5_statistic,
            "df": t5_df,
            "p_value": t5_p_value,
        },
    ]
    for row in hypothesis_rows:
        row["decision"] = (
            "reject_H0" if row["p_value"] < ALPHA else "fail_to_reject_H0"
        )
    pd.DataFrame(
        hypothesis_rows,
        columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
    ).to_csv(OUTPUT_DIR / "hypothesis_tests.csv", index=False)

    confidence_interval_rows = []
    for city, city_values in zip(metro_cities, metro_groups):
        city_n = len(city_values)
        city_mean = np.mean(city_values)
        margin = (
            stats.t.ppf(0.975, df=city_n - 1)
            * np.std(city_values, ddof=1)
            / np.sqrt(city_n)
        )
        confidence_interval_rows.append(
            {
                "city": city,
                "n": city_n,
                "mean": city_mean,
                "ci_low": city_mean - margin,
                "ci_high": city_mean + margin,
            }
        )
    pd.DataFrame(
        confidence_interval_rows,
        columns=["city", "n", "mean", "ci_low", "ci_high"],
    ).to_csv(OUTPUT_DIR / "confidence_intervals.csv", index=False)

    error_rate_rows = []
    for true_mean, sample_size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        shifted_population = values + (true_mean - np.mean(values))
        rng = np.random.default_rng(11)
        critical_value = stats.t.ppf(0.975, df=sample_size - 1)
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(shifted_population, size=sample_size, replace=True)
            statistic = (np.mean(sample) - 24) / (
                np.std(sample, ddof=1) / np.sqrt(sample_size)
            )
            rejections += abs(statistic) > critical_value
        error_rate_rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": rejections / 2000,
            }
        )
    pd.DataFrame(
        error_rate_rows, columns=["true_mean", "sample_size", "rejection_rate"]
    ).to_csv(OUTPUT_DIR / "error_rates.csv", index=False)

    print(descriptives.to_string(index=False))
    print(pd.DataFrame(outliers).to_string(index=False))
    print(sampling.to_string(index=False))
    print(json.dumps(clt, indent=2))
    print(pd.DataFrame(hypothesis_rows).to_string(index=False))
    print(pd.DataFrame(confidence_interval_rows).to_string(index=False))
    print(pd.DataFrame(error_rate_rows).to_string(index=False))


if __name__ == "__main__":
    main()
