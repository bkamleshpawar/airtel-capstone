"""Part A: audit the subscribers, then clean all three sources."""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from part_a_ingest import run_ingest

MISSING = {"", "NA", "null", "None"}   # what counts as "missing"

FINAL_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]
TICKET_COLUMNS = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
                  "priority", "city", "agent_id", "resolution_hours", "text"]


# ---------------------------------------------------------------- AUDIT (Task 3)
def is_missing(series):
    return series.str.strip().isin(MISSING)


def audit_subscribers():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    exact_dups = int(raw.duplicated().sum())
    key_dups = int(raw.drop_duplicates().duplicated(subset="subscriber_id").sum())
    usable = tenure.between(1, 72) & (charges > 0)
    mismatch = usable & (total != tenure * charges)
    dates = pd.to_datetime(raw["signup_date"], errors="coerce")
    plan_filled = ~is_missing(raw["plan_id"])
    unknown_plan = plan_filled & ~raw["plan_id"].isin(plans["plan_id"])

    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", exact_dups),
        ("key_duplicate_rows_after_exact", key_dups),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(dates.isna().sum())),
        ("unknown_plan_id", int(unknown_plan.sum())),
    ]
    os.makedirs("outputs", exist_ok=True)
    report = pd.DataFrame(checks, columns=["check", "value"])
    report.to_csv("outputs/audit_report.csv", index=False)
    return report


# ------------------------------------------------- CLEANING RULES (Task 5)
# Every step takes a DataFrame and returns a NEW one (df.copy()), so the
# original is never changed and the whole run can be repeated safely.

def step1_trim(df):
    """Rule 1: trim every column and collapse repeated inner spaces."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    """Rule 2: turn "", NA, null, None into real missing values
    (except cancellation_reason, where empty is legitimate)."""
    df = df.copy()
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].mask(df[col].isin(MISSING))
    return df


def step3_text(df):
    """Rule 3: tidy name, phone, contract and city."""
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]  # last 10 digits
    df["contract"] = (df["contract"].str.lower()
                      .str.replace(" ", "-", regex=False)
                      .str.replace("mnth-to-month", "month-to-month", regex=False))
    df["city"] = df["city"].str.title()
    return df


def step4_duplicates(df):
    """Rule 4: drop exact duplicates, then keep the latest row per subscriber_id."""
    df = df.copy()
    before = len(df)
    df = df.drop_duplicates()                       # keeps the first copy
    exact_dropped = before - len(df)

    df["_order"] = range(len(df))                   # position in the file, for ties
    df = df.sort_values(["subscriber_id", "last_updated", "_order"])
    before = len(df)
    df = df.drop_duplicates(subset="subscriber_id", keep="last")   # latest wins
    stale_dropped = before - len(df)
    df = df.drop(columns="_order")
    return df, exact_dropped, stale_dropped


def step5_reject(df, plans):
    """Rule 5: reject rows whose plan_id is missing or not in plans.csv."""
    df = df.copy()
    no_plan = df["plan_id"].isna()
    bad_plan = ~no_plan & ~df["plan_id"].isin(plans["plan_id"])
    rejected = [("subscriber", sid, "missing_plan_id") for sid in df.loc[no_plan, "subscriber_id"]]
    rejected += [("subscriber", sid, "unknown_plan_id") for sid in df.loc[bad_plan, "subscriber_id"]]
    return df[~(no_plan | bad_plan)].copy(), rejected


def step6_numbers(df):
    """Rule 6: convert to numbers; impossible values become missing."""
    df = df.copy()
    for col in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
                "total_billed_inr", "retention_offer_declined", "churned"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[~(df["monthly_charges_inr"] > 0), "monthly_charges_inr"] = np.nan
    return df


def step7_impute(df):
    """Rule 7: fill the gaps with medians, and remember which values were filled."""
    df = df.copy()
    for col in ["tenure_months", "support_calls_30d"]:
        df[col + "_imputed"] = df[col].isna()
        df[col] = df[col].fillna(df[col].median())
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def step8_dates(df):
    """Rule 8: signup_date as YYYY-MM-DD; unreadable dates become empty + flagged."""
    df = df.copy()
    dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = dates.isna()
    df["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    """Rule 9: flag rows where total_billed differs from tenure x charges.
    Only rows where neither value was imputed are judged. Totals are not altered."""
    df = df.copy()
    both_real = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    differs = df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = both_real & differs
    return df


def step10_finish(df):
    """Rule 10: sort, make whole numbers real integers, keep the 19 columns."""
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[col] = df[col].astype(int)
    return df[FINAL_COLUMNS]


def clean_subscribers():
    """Run all ten rules in order. Returns the clean table, a log and rejected rows."""
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    df = step1_trim(raw)
    df = step2_missing(df)
    df = step3_text(df)
    df, exact_dropped, stale_dropped = step4_duplicates(df)
    df, rejected = step5_reject(df, plans)
    df = step6_numbers(df)
    df = step7_impute(df)
    df = step8_dates(df)
    df = step9_billing(df)
    df = step10_finish(df)

    log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df, log, rejected


def file_hash(path):
    """SHA-256 fingerprint of a file: the same content always gives the same fingerprint."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# ------------------------------------------------ TICKETS and USAGE (Task 5)
def clean_tickets(subscribers):
    rows = run_ingest()                              # fetch + remove repeated ticket_id
    tickets = pd.DataFrame(rows)[TICKET_COLUMNS]
    known = tickets["subscriber_id"].isin(subscribers["subscriber_id"])
    rejected = [("ticket", t, "orphan_subscriber") for t in tickets.loc[~known, "ticket_id"]]
    tickets = tickets[known].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    return tickets, rejected


def clean_usage(subscribers):
    usage = pd.read_csv("data/monthly_usage.csv", dtype=str, keep_default_na=False)
    known = usage["subscriber_id"].isin(subscribers["subscriber_id"])
    rejected = [("monthly_usage", s + "|" + m, "orphan_subscriber")
                for s, m in zip(usage.loc[~known, "subscriber_id"], usage.loc[~known, "month"])]
    return usage[known].copy(), rejected

# ------------------------------------------- IMPUTATION EXPERIMENT (Task 6)
def imputation_experiment():
    """Hide 200 known charges, guess them 3 ways, measure the average mistake."""
    subs = pd.read_csv("data/clean/subscribers.csv")

    # Keep only subscribers whose charge was real in the raw file (not guessed by us)
    known = subs[~subs["monthly_charges_inr_imputed"]]
    known = known.sort_values("subscriber_id").reset_index(drop=True)

    # Pick 200 rows at random; Random(7) makes the pick the same every time
    rng = random.Random(7)
    hidden_positions = rng.sample(range(len(known)), 200)
    hidden = known.loc[hidden_positions]          # the 200 we pretend not to know
    rest = known.drop(index=hidden_positions)     # ev  erything else, used to guess

    truth = hidden["monthly_charges_inr"]

    # Guess 1 and 2: one single number for everybody
    guess_mean = rest["monthly_charges_inr"].mean()
    guess_median = rest["monthly_charges_inr"].median()

    # Guess 3: the median of the SAME plan as each hidden subscriber
    plan_medians = rest.groupby("plan_id")["monthly_charges_inr"].median()
    guess_plan = hidden["plan_id"].map(plan_medians)

    def mae(guess):
        """Mean absolute error: the average size of the mistake, in rupees."""
        return round(float((truth - guess).abs().mean()), 2)

    result = pd.DataFrame({
        "strategy": ["global_mean", "global_median", "plan_median"],
        "mae_inr": [mae(guess_mean), mae(guess_median), mae(guess_plan)],
    })
    result.to_csv("outputs/imputation_experiment.csv", index=False)
    return result

# ------------------------------------------------------------------- MAIN
def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    print(audit_subscribers().to_string(index=False))

    # Run the whole cleaning TWICE and compare fingerprints: proves it is repeatable
    hashes = []
    for run in (1, 2):
        subs, log, rejected = clean_subscribers()
        subs.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(file_hash("data/clean/subscribers.csv"))

    tickets, rejected_t = clean_tickets(subs)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage, rejected_u = clean_usage(subs)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    all_rejected = rejected + rejected_t + rejected_u
    pd.DataFrame(all_rejected, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False)

    log.update({
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_t),
        "rejected_usage_rows": len(rejected_u),
        "sha256_run1": hashes[0],
        "sha256_run2": hashes[1],
    })
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    print(imputation_experiment().to_string(index=False))


if __name__ == "__main__":
    main()