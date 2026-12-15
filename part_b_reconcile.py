"""Part B, Task 4: check the SQL answers against pandas and DuckDB.

Why the tolerance is 0.01 + 1e-9 and not just 0.01:
SQLite rounds an exact half away from zero (-15.625 -> -15.63) while pandas
rounds it to the even digit (-15.625 -> -15.62), so the two engines can differ by
exactly 0.01 (example: S1861 in q08). Computers store decimals with tiny errors, so
that difference can show up as 0.010000000000001563, which fails a plain
"<= 0.01" test. The extra 1e-9 absorbs that error.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOLERANCE = 0.01 + 1e-9


# ---------------------------------------------------------------- helpers
def read_queries():
    """Read queries.sql and return {query name: SQL text}, like run_queries.py does."""
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def same(a, b):
    """True when two tables have the same shape, columns and values.
    Numbers may differ by the tolerance; text must be identical."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for col in a.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            ok = np.allclose(x.to_numpy(float), y.to_numpy(float),
                             atol=TOLERANCE, rtol=0, equal_nan=True)
            if not ok:
                return False
        elif x.astype(str).tolist() != y.astype(str).tolist():
            return False
    return True


# ------------------------------------------------ the same questions in pandas
def pandas_q02(subs, plans):
    joined = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    g = joined.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                      avg_charges_inr=("monthly_charges_inr", "mean"),
                                      churned=("churned", "sum")).reset_index()
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]]


def pandas_q03(subs, plans):
    joined = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    # count() skips empty cells, so P08 (no subscribers) gets 0, like COUNT(s.subscriber_id)
    g = joined.groupby(["plan_id", "plan_name"])["subscriber_id"].count()
    return g.reset_index(name="subscribers")


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),   # both lists stacked, repeats kept
        "n_union": len(billing | router),            # repeats removed
        "n_intersect": len(billing & router),        # on both lists
        "n_billing_only": len(billing - router),     # on the first list only
    }])


def pandas_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                      ascending=[True, False, True])
    by_city = d.groupby("city")["monthly_charges_inr"]
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = by_city.rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = by_city.rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = by_city.transform("mean").round(2)
    top = d[d["row_num"] <= 3].sort_values(["city", "row_num"]).reset_index(drop=True)
    return top[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
                "dense_rnk", "city_avg_charges_inr"]]


def pandas_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    by_sub = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = by_sub.shift(1)                                # previous month
    u["usage_3m_avg_gb"] = by_sub.transform(lambda x: x.rolling(3, min_periods=1).mean())
    oct_rows = u[u["month"] == "2026-10"].copy()
    oct_rows["usage_oct_gb"] = oct_rows["data_gb"]
    oct_rows["usage_change_pct"] = (100.0 * (oct_rows["usage_oct_gb"] - oct_rows["usage_sep_gb"])
                                    / oct_rows["usage_sep_gb"]).round(2)
    oct_rows["usage_3m_avg_gb"] = oct_rows["usage_3m_avg_gb"].round(2)
    oct_rows = oct_rows.sort_values("subscriber_id").reset_index(drop=True)
    return oct_rows[["subscriber_id", "usage_oct_gb", "usage_sep_gb",
                     "usage_change_pct", "usage_3m_avg_gb"]]


# ------------------------------------------------------ the same questions in DuckDB
DUCK_Q07 = """
WITH ranked AS (
    SELECT city, subscriber_id, monthly_charges_inr,
           ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
           RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
           DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg
    FROM subscribers)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       ROUND(city_avg, 2) AS city_avg_charges_inr
FROM ranked WHERE row_num <= 3 ORDER BY city, row_num
"""

DUCK_Q08 = """
WITH monthly AS (
    SELECT subscriber_id, month, data_gb,
           LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev_gb,
           AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS avg_3m
    FROM monthly_usage)
SELECT subscriber_id, data_gb AS usage_oct_gb, prev_gb AS usage_sep_gb,
       ROUND(100.0 * (data_gb - prev_gb) / prev_gb, 2) AS usage_change_pct,
       ROUND(avg_3m, 2) AS usage_3m_avg_gb
FROM monthly WHERE month = '2026-10' ORDER BY subscriber_id
"""


def duck_run(subs, usage, sql):
    con = duckdb.connect()
    con.register("subscribers", subs)       # lets DuckDB see the pandas tables as SQL tables
    con.register("monthly_usage", usage)
    return con.execute(sql).df()


def stopwatch(function):
    """Run function() and return (its result, seconds it took)."""
    start = time.perf_counter()
    result = function()
    return result, round(time.perf_counter() - start, 4)


# ------------------------------------------------------------------- main
def main():
    # Part D reads outputs/subscriber_features.csv, which is the q09 result under a second name
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    queries = read_queries()
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    subs = pd.read_csv("data/clean/subscribers.csv")
    plans = pd.read_csv("data/plans.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    def sqlite_run(name):
        return pd.read_sql_query(queries[name], con)

    rows = []   # the reconciliation table

    def record(query, engine, sql_df, other_df):
        rows.append({"query": query, "engine": engine, "rows_sql": len(sql_df),
                     "rows_other": len(other_df), "match": same(sql_df, other_df)})

    # five SQL answers against pandas
    record("q02", "pandas", sqlite_run("q02_plan_summary"), pandas_q02(subs, plans))
    record("q03", "pandas", sqlite_run("q03_plan_leftjoin"), pandas_q03(subs, plans))
    record("q05", "pandas", sqlite_run("q05_set_operations"), pandas_q05(tickets))
    record("q07", "pandas", sqlite_run("q07_top_per_city"), pandas_q07(subs))
    record("q08", "pandas", sqlite_run("q08_usage_trend"), pandas_q08(usage))
    # and q07 against DuckDB
    record("q07", "duckdb", sqlite_run("q07_top_per_city"), duck_run(subs, usage, DUCK_Q07))
    pd.DataFrame(rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # q01 without its LIMIT / OFFSET: how many rows match the filter in total?
    unpaged_sql = re.sub(r"LIMIT\s+\d+\s+OFFSET\s+\d+", "", queries["q01_filter"])
    n_unpaged = len(pd.read_sql_query(unpaged_sql, con))
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write(str(n_unpaged) + "\n")

    # timing q07 and q08 in the three engines (informational only)
    timing = []
    for query, sqlite_name, pandas_fn, duck_sql in [
            ("q07", "q07_top_per_city", lambda: pandas_q07(subs), DUCK_Q07),
            ("q08", "q08_usage_trend", lambda: pandas_q08(usage), DUCK_Q08)]:
        timing.append(("sqlite", query, stopwatch(lambda: sqlite_run(sqlite_name))[1]))
        timing.append(("pandas", query, stopwatch(pandas_fn)[1]))
        timing.append(("duckdb", query, stopwatch(lambda: duck_run(subs, usage, duck_sql))[1]))
    pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False)
    print(pd.DataFrame(timing, columns=["engine", "query", "seconds"]).to_string(index=False))
    print("q01 unpaged rows:", n_unpaged)
    con.close()


if __name__ == "__main__":
    main()