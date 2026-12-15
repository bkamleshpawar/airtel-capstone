"""Part C: statistical evidence on the closed tickets (and the agents file)."""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    """Read the clean tickets and keep only closed ones (resolution_hours filled in).
    The row order of the file is kept, because later random draws depend on it."""
    tickets = pd.read_csv("data/clean/tickets.csv")
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def p_two_sided(t, df):
    """p-value of a t statistic: the chance of a result at least this extreme in either direction."""
    return float(2 * stats.t.sf(abs(t), df))


def decide(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


# ----------------------------------------------------------- Task 1
def descriptives_and_outliers(hours):
    q1, q3 = hours.quantile(0.25), hours.quantile(0.75)
    iqr = q3 - q1
    desc = [("n", len(hours)), ("mean", hours.mean()), ("median", hours.median()),
            ("std_sample", hours.std(ddof=1)), ("std_population", hours.std(ddof=0)),
            ("skew", hours.skew()), ("q1", q1), ("q3", q3)]
    pd.DataFrame([(m, round(float(v), 4)) for m, v in desc],
                 columns=["metric", "value"]).to_csv("outputs/descriptives.csv", index=False)

    rows = []
    for k in (1.0, 1.5, 3.0):                       # IQR rule: above Q3 + k x IQR
        rows.append(("iqr", k, int((hours > q3 + k * iqr).sum())))
    z = (hours - hours.mean()) / hours.std(ddof=0)  # z-score with the population std
    rows.append(("zscore", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv(
        "outputs/outliers.csv", index=False)


# ----------------------------------------------------------- Task 2    
def sampling_and_clt(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)

    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = []
    for method, s in samples.items():
        mean_error = abs(s["resolution_hours"].mean() - pop_mean)
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        tvd = 0.5 * (share - pop_share).abs().sum()   # half the sum of the differences
        rows.append((method, len(s), round(float(mean_error), 4), round(float(tvd), 4)))
    pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).to_csv(
        "outputs/sampling.csv", index=False)

    # CLT: take 500 samples of 50 (with replacement) and look at the 500 averages
    values = df["resolution_hours"].to_numpy()
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    theoretical = values.std() / np.sqrt(50)          # numpy std divides by n (population)
    empirical = means.std(ddof=1)
    clt = {"empirical_sd_of_means": round(float(empirical), 4),
           "theoretical_se": round(float(theoretical), 4),
           "ratio": round(float(empirical / theoretical), 4),
           "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)


# ----------------------------------------------------------- Task 3
def hypothesis_tests(df):
    hours = df["resolution_hours"]
    rows = []

    # T1: one-sample t test, H0: mean = 24
    n = len(hours)
    t1 = (hours.mean() - 24) / (hours.std(ddof=1) / np.sqrt(n))
    p = p_two_sided(t1, n - 1)
    rows.append(("T1", "mean resolution time equals 24 hours (one-sample t)", t1, n - 1, p))

    # T2: weekday vs weekend, Welch standard error with n1 + n2 - 2 degrees of freedom
    day = pd.to_datetime(df["created_at"]).dt.day_of_week       # Monday = 0 ... Sunday = 6
    weekday, weekend = hours[day < 5], hours[day >= 5]
    n1, n2 = len(weekday), len(weekend)
    se = np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    t2 = (weekday.mean() - weekend.mean()) / se
    p = p_two_sided(t2, n1 + n2 - 2)
    rows.append(("T2", "weekday and weekend tickets have equal mean time (two-sample t)",
                 t2, n1 + n2 - 2, p))

    # T3: paired t test on the 30 agents, before minus after training
    agents = pd.read_csv("data/agents.csv")
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p = p_two_sided(t3, len(d) - 1)
    rows.append(("T3", "mean difference before - after training is 0 (paired t)",
                 t3, len(d) - 1, p))

    # T4: one-way ANOVA across the four metro cities (df written = between groups = 3)
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"] for c in METROS]
    f_stat, p = stats.f_oneway(*groups)
    rows.append(("T4", "four metro cities have equal mean time (one-way ANOVA)",
                 f_stat, len(METROS) - 1, p))

    # T5: chi-square test of independence, city against channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "channel mix does not depend on city (chi-square)", chi2, dof, p))

    out = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value"])
    out["statistic"] = out["statistic"].astype(float).round(4)
    out["decision"] = out["p_value"].apply(decide)
    out.to_csv("outputs/hypothesis_tests.csv", index=False)


# ----------------------------------------------------------- Task 4
def intervals_and_error_rates(df):
    rows = []
    for city in METROS:
        x = df.loc[df["city"] == city, "resolution_hours"]
        n = len(x)
        t = stats.t.ppf(0.975, n - 1)
        half = t * x.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, round(float(x.mean()), 4),
                     round(float(x.mean() - half), 4), round(float(x.mean() + half), 4)))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
        "outputs/confidence_intervals.csv", index=False)

    # Simulated studies: how often does the t test reject "mean = 24"?
    values = df["resolution_hours"].to_numpy()
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        population = values - values.mean() + true_mean   # shift so its mean is true_mean
        rng = np.random.default_rng(11)                   # fresh generator for each scenario
        critical = stats.t.ppf(0.975, size - 1)
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(population, size=size, replace=True)
            t = (sample.mean() - 24) / (sample.std(ddof=1) / np.sqrt(size))
            if abs(t) > critical:
                rejections += 1
        rows.append((true_mean, size, rejections / 2000))
    pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        "outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    print("closed tickets:", len(df))
    descriptives_and_outliers(df["resolution_hours"])
    sampling_and_clt(df)
    hypothesis_tests(df)
    intervals_and_error_rates(df)
    print(pd.read_csv("outputs/hypothesis_tests.csv").drop(columns="description").to_string(index=False))


if __name__ == "__main__":
    main()