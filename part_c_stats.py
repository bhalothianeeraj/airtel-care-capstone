"""Part C — Statistical Evidence: descriptives, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""

import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets() -> pd.DataFrame:
    df = pd.read_csv("data/clean/tickets.csv")
    closed = df[df["resolution_hours"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    return closed


def compute_descriptives_and_outliers(closed: pd.DataFrame) -> None:
    s = closed["resolution_hours"]
    n = int(len(s))
    mean = float(s.mean())
    median = float(s.median())
    std_sample = float(s.std(ddof=1))
    std_pop = float(s.std(ddof=0))
    skew = float(s.skew())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": round(mean, 4)},
        {"metric": "median", "value": round(median, 4)},
        {"metric": "std_sample", "value": round(std_sample, 4)},
        {"metric": "std_population", "value": round(std_pop, 4)},
        {"metric": "skew", "value": round(skew, 4)},
        {"metric": "q1", "value": round(q1, 4)},
        {"metric": "q3", "value": round(q3, 4)},
    ]
    pd.DataFrame(desc_rows).to_csv("outputs/descriptives.csv", index=False)

    z_scores = np.abs((s.to_numpy() - mean) / std_pop)
    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int((s > q3 + 1.0 * iqr).sum())},
        {"method": "iqr", "parameter": 1.5, "count": int((s > q3 + 1.5 * iqr).sum())},
        {"method": "iqr", "parameter": 3.0, "count": int((s > q3 + 3.0 * iqr).sum())},
        {"method": "z_score", "parameter": 3, "count": int((z_scores > 3).sum())},
    ]
    pd.DataFrame(outlier_rows).to_csv("outputs/outliers.csv", index=False)


def compute_sampling_and_clt(closed: pd.DataFrame) -> None:
    pop_mean = float(closed["resolution_hours"].mean())
    pop_city_shares = closed["city"].value_counts(normalize=True)
    all_cities = pop_city_shares.index

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(
        frac=400 / len(closed), random_state=7
    )
    convenience = closed.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for method_name, sample_df in [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]:
        mean_err = abs(float(sample_df["resolution_hours"].mean()) - pop_mean)
        sample_shares = (
            sample_df["city"]
            .value_counts(normalize=True)
            .reindex(all_cities, fill_value=0.0)
        )
        tvd = 0.5 * float(np.abs(sample_shares - pop_city_shares).sum())
        sampling_rows.append(
            {
                "method": method_name,
                "n": int(len(sample_df)),
                "mean_error": round(mean_err, 4),
                "city_tvd": round(tvd, 4),
            }
        )
    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    # Central Limit Theorem simulation: 500 samples of size 50 with replacement
    values = closed["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    sample_means = np.array(
        [rng.choice(values, size=50, replace=True).mean() for _ in range(500)]
    )

    empirical_sd = float(np.std(sample_means, ddof=1))
    theoretical_se = float(np.std(values, ddof=0) / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(empirical_sd, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(empirical_sd / theoretical_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)


def compute_hypothesis_tests(closed: pd.DataFrame) -> None:
    alpha = 0.05
    rows = []

    def decision(p: float) -> str:
        return "reject_H0" if p < alpha else "fail_to_reject_H0"

    # T1: One-sample t-test (H0: mean = 24 hours, two-sided)
    vals = closed["resolution_hours"].to_numpy()
    n1 = len(vals)
    t1_stat = float((np.mean(vals) - 24.0) / (np.std(vals, ddof=1) / np.sqrt(n1)))
    t1_df = n1 - 1
    t1_p = float(2 * stats.t.sf(abs(t1_stat), t1_df))
    rows.append(
        {
            "test_id": "T1",
            "description": "One-sample t-test: closed ticket mean resolution hours vs 24",
            "statistic": round(t1_stat, 4),
            "df": t1_df,
            "p_value": t1_p,
            "decision": decision(t1_p),
        }
    )

    # T2: Two-sample t-test: weekday (Mon-Fri) vs weekend (Sat-Sun)
    dow = pd.to_datetime(closed["created_at"]).dt.dayofweek
    wd = closed.loc[dow < 5, "resolution_hours"].to_numpy()
    we = closed.loc[dow >= 5, "resolution_hours"].to_numpy()
    s_wd = np.std(wd, ddof=1)
    s_we = np.std(we, ddof=1)
    t2_stat = float(
        (np.mean(wd) - np.mean(we)) / np.sqrt((s_wd**2) / len(wd) + (s_we**2) / len(we))
    )
    t2_df = len(wd) + len(we) - 2
    t2_p = float(2 * stats.t.sf(abs(t2_stat), t2_df))
    rows.append(
        {
            "test_id": "T2",
            "description": "Two-sample t-test: weekday vs weekend resolution hours",
            "statistic": round(t2_stat, 4),
            "df": t2_df,
            "p_value": t2_p,
            "decision": decision(t2_p),
        }
    )

    # T3: Paired t-test: agents hours_before - hours_after
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    t3_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(len(diff))))
    t3_df = len(diff) - 1
    t3_p = float(2 * stats.t.sf(abs(t3_stat), t3_df))
    rows.append(
        {
            "test_id": "T3",
            "description": "Paired t-test: agent resolution hours before vs after training",
            "statistic": round(t3_stat, 4),
            "df": t3_df,
            "p_value": t3_p,
            "decision": decision(t3_p),
        }
    )

    # T4: One-way ANOVA across the four metro cities
    metro = closed[closed["city"].isin(METRO_CITIES)]
    groups = [
        metro.loc[metro["city"] == city, "resolution_hours"].to_numpy()
        for city in METRO_CITIES
    ]
    f_stat, t4_p = stats.f_oneway(*groups)
    t4_df = len(METRO_CITIES) - 1  # between-groups df = 3
    rows.append(
        {
            "test_id": "T4",
            "description": "One-way ANOVA: resolution hours across 4 metro cities",
            "statistic": round(float(f_stat), 4),
            "df": t4_df,
            "p_value": float(t4_p),
            "decision": decision(float(t4_p)),
        }
    )

    # T5: Chi-square test of independence: 4 metro cities vs channel
    ct = pd.crosstab(metro["city"], metro["channel"])
    chi2_stat, t5_p, t5_df, _ = stats.chi2_contingency(ct)
    rows.append(
        {
            "test_id": "T5",
            "description": "Chi-square test of independence: 4 metro cities vs channel",
            "statistic": round(float(chi2_stat), 4),
            "df": int(t5_df),
            "p_value": float(t5_p),
            "decision": decision(float(t5_p)),
        }
    )

    pd.DataFrame(rows).to_csv("outputs/hypothesis_tests.csv", index=False)


def compute_intervals_and_error_rates(closed: pd.DataFrame) -> None:
    # 95% confidence intervals for the 4 metro cities
    ci_rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy()
        n = len(vals)
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, n - 1))
        ci_rows.append(
            {
                "city": city,
                "n": n,
                "mean": round(mean, 4),
                "ci_low": round(mean - t_crit * se, 4),
                "ci_high": round(mean + t_crit * se, 4),
            }
        )
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # Simulated Type I error and statistical power (2,000 studies per scenario)
    values = closed["resolution_hours"].to_numpy()
    orig_mean = float(np.mean(values))
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    n_studies = 2000

    err_rows = []
    for true_mean, sample_size in scenarios:
        shifted = values - orig_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, sample_size - 1))
        rejections = 0
        for _ in range(n_studies):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            t_stat = (np.mean(sample) - 24.0) / (
                np.std(sample, ddof=1) / np.sqrt(sample_size)
            )
            if abs(t_stat) > t_crit:
                rejections += 1
        err_rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": round(rejections / n_studies, 4),
            }
        )
    pd.DataFrame(err_rows).to_csv("outputs/error_rates.csv", index=False)


def main() -> None:
    os.makedirs("outputs", exist_ok=True)
    closed = load_closed_tickets()
    compute_descriptives_and_outliers(closed)
    compute_sampling_and_clt(closed)
    compute_hypothesis_tests(closed)
    compute_intervals_and_error_rates(closed)
    print("Part C statistics complete.")


if __name__ == "__main__":
    main()