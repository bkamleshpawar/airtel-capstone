"""Part B, Tasks 1 and 2: build data/care.db, load the clean data, test the constraints."""
import os
import sqlite3

import pandas as pd


def connect():
    """Open the database. SQLite ignores foreign keys unless every connection
    switches them on, so this line is essential."""
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def to_rows(df):
    """Turn a DataFrame into a list of rows for SQLite.
    Empty cells (NaN) become None, which SQLite stores as NULL."""
    df = df.astype(object).where(df.notna(), None)
    return df.values.tolist()


def insert_table(con, name, df):
    columns = ", ".join(df.columns)
    marks = ", ".join("?" * len(df.columns))      # one ? per column
    sql = "INSERT INTO %s (%s) VALUES (%s)" % (name, columns, marks)
    con.executemany(sql, to_rows(df))


def build():
    # Delete the old database first, so running the script again always starts fresh
    if os.path.exists("data/care.db"):
        os.remove("data/care.db")
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())               # creates the five empty tables

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    # Phone must stay text; keep_default_na=False keeps empty text as "" for now
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str},
                       keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    # subscribers: Yes/No becomes 1/0, and empty text becomes NaN (then NULL)
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    subs["signup_date"] = subs["signup_date"].where(subs["signup_date"] != "")
    subs["cancellation_reason"] = subs["cancellation_reason"].where(
        subs["cancellation_reason"] != "")
    # The *_imputed and flag columns are cleaning notes, so they stay out of the database
    sub_cols = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
                "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
                "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
    subs = subs[sub_cols]

    # Load parents before children: a ticket needs its subscriber to exist already
    insert_table(con, "plans", plans)
    insert_table(con, "agents", agents)
    insert_table(con, "subscribers", subs)
    insert_table(con, "tickets", tickets)
    insert_table(con, "monthly_usage", usage)
    con.commit()

    # db_counts.csv: how many rows each table holds
    rows = []
    for table in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        n = con.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
        rows.append((table, n))
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(rows, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    con.close()


# The start of every subscriber insert is the same, so we write it once
SUB_START = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, "
             "tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned) ")


def constraint_tests():
    """Try five illegal inserts (each must fail) and one defaults test."""
    con = connect()
    tests = [
        # plan P99 does not exist -> foreign key must refuse
        ("fk_unknown_plan",
         SUB_START + "VALUES ('S9001', 'Test One', '9000000001', 'Delhi', 'P99', "
                     "'one-year', 10, 500, 1, 0, 0)"),
        # S0001 already exists -> primary key must refuse
        ("pk_duplicate",
         SUB_START + "VALUES ('S0001', 'Test Two', '9000000002', 'Delhi', 'P01', "
                     "'one-year', 10, 500, 1, 0, 0)"),
        # reuse the phone number of an existing subscriber -> UNIQUE must refuse
        ("unique_phone",
         SUB_START + "SELECT 'S9003', 'Test Three', phone, 'Delhi', 'P01', "
                     "'one-year', 10, 500, 1, 0, 0 FROM subscribers LIMIT 1"),
        # empty name -> NOT NULL must refuse
        ("not_null_name",
         SUB_START + "VALUES ('S9004', NULL, '9000000004', 'Delhi', 'P01', "
                     "'one-year', 10, 500, 1, 0, 0)"),
        # ticket for a subscriber that does not exist -> foreign key must refuse
        ("fk_unknown_subscriber",
         "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, "
         "priority, city, agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', "
         "'2026-08-02T10:00:00', 'billing', 'app', 'Low', 'Delhi', 'A01', 5.0, 'test')"),
    ]

    results = []
    for name, sql in tests:
        try:
            con.execute(sql)
            results.append((name, False, "no error: the rule did not work"))
        except sqlite3.IntegrityError as error:
            results.append((name, True, str(error)))   # the message names the broken rule
        con.rollback()                                 # undo, so the counts stay the same

    # Sixth test: give no country and no support_calls_30d, then read back the defaults
    con.execute(SUB_START + "VALUES ('S9006', 'Test Six', '9000000006', 'Delhi', 'P01', "
                            "'one-year', 10, 500, 1, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9006'"
    ).fetchone()
    results.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()

    report = pd.DataFrame(results, columns=["test", "raised", "message"])
    report.to_csv("outputs/constraint_tests.csv", index=False)
    print(report.to_string(index=False))
    con.close()


if __name__ == "__main__":
    build()
    print(pd.read_csv("outputs/db_counts.csv").to_string(index=False))
    constraint_tests()