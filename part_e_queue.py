"""E5: priority queue. Compare an urgency-only queue with a risk-aware queue."""
import json

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def build_table():
    """One row per accepted extraction, with created_at and the subscriber's risk."""
    results = pd.read_csv("outputs/extraction_results.csv", dtype=str, keep_default_na=False)
    results = results[results["status"] == "accepted"]
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    scores = pd.read_csv("outputs/churn_scores.csv")
    scores["subscriber_id"] = scores["subscriber_id"].astype(str)

    table = results.merge(tickets[["ticket_id", "subscriber_id", "created_at"]], on="ticket_id")
    table = table.merge(scores, on="subscriber_id")
    return table


def make_queue(table, risk_aware):
    """Sort on the whole key tuple, so no tie remains (ticket_id is unique)."""
    def key(row):
        if risk_aware:
            return (URGENCY_RANK[row["urgency"]], BAND_RANK[row["risk_band"]],
                    row["created_at"], row["ticket_id"])
        return (URGENCY_RANK[row["urgency"]], row["created_at"], row["ticket_id"])

    rows = sorted(table.to_dict("records"), key=key)
    return pd.DataFrame(rows[:QUEUE_SIZE])


def churn_rate(queue, churn_by_subscriber):
    """Share of the queue's DISTINCT subscribers who really churned."""
    subscribers = queue["subscriber_id"].unique()
    return len(subscribers), float(churn_by_subscriber.loc[subscribers].mean())


def main():
    table = build_table()
    features = pd.read_csv("outputs/subscriber_features.csv")
    churn_by_subscriber = features.set_index("subscriber_id")["churned"]
    base_rate = float(churn_by_subscriber.mean())

    urgency_queue = make_queue(table, risk_aware=False)
    risk_queue = make_queue(table, risk_aware=True)

    risk_queue[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)

    n_urgency, rate_urgency = churn_rate(urgency_queue, churn_by_subscriber)
    n_risk, rate_risk = churn_rate(risk_queue, churn_by_subscriber)
    evaluation = {
        "base_churn_rate": round(base_rate, 4),
        "urgency_only_distinct_subscribers": n_urgency,
        "urgency_only_churn_rate": round(rate_urgency, 4),
        "risk_aware_distinct_subscribers": n_risk,
        "risk_aware_churn_rate": round(rate_risk, 4),
        "risk_aware_lift": round(rate_risk / base_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_queue["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(evaluation)
    print(risk_queue.head(3).to_string(index=False))


if __name__ == "__main__":
    main()