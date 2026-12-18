"""E1: extract ticket facts with retries, and measure what each extra attempt buys."""
import json

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask the model up to max_attempts times. Returns a dictionary describing what happened."""
    feedback = ""
    prompt_chars = 0
    failure = ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as error:
            failure, why = "parse", str(error)
        else:
            problems = check(result)
            if not problems:
                return {"status": "accepted", "attempts": attempt, "failure_reason": "",
                        "result": result, "prompt_chars": prompt_chars}
            failure, why = "validation", "; ".join(problems)
        # The next prompt carries the feedback; the word 'invalid' makes the model repair itself
        feedback = "Your previous response was invalid: %s. Reply again with only valid JSON." % why
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": failure,
            "result": None, "prompt_chars": prompt_chars}


def main():
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    sample = tickets.sort_values("ticket_id").head(300)          # first 300 rows
    ids = sample["ticket_id"].tolist()
    categories = sample["category"].tolist()
    raw_texts = sample["text"].tolist()
    texts = [clean_for_prompt(t) for t in raw_texts]

    # prompt_cleaning.json
    before = sum(len(t) for t in raw_texts)
    after = sum(len(t) for t in texts)
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    # extraction_tradeoff.csv: run the whole sample with 1, 2 and 3 attempts
    rows, results_for_2 = [], None
    for max_attempts in (1, 2, 3):
        results = [extract(i, t, max_attempts) for i, t in zip(ids, texts)]
        accepted = sum(r["status"] == "accepted" for r in results)
        calls = sum(r["attempts"] for r in results)       # a rejected ticket counts max_attempts calls
        rows.append((max_attempts, accepted, len(results) - accepted,
                     round(calls / len(results), 4), sum(r["prompt_chars"] for r in results)))
        if max_attempts == 2:
            results_for_2 = results
    pd.DataFrame(rows, columns=["max_attempts", "accepted", "rejected", "mean_attempts",
                                "prompt_chars"]).to_csv("outputs/extraction_tradeoff.csv", index=False)

    # extraction_results.csv (max_attempts = 2)
    out = []
    for ticket_id, r in zip(ids, results_for_2):
        ok = r["status"] == "accepted"
        out.append((ticket_id, r["status"], r["attempts"], r["failure_reason"],
                    r["result"]["issue_type"] if ok else "",
                    r["result"]["urgency"] if ok else ""))
    pd.DataFrame(out, columns=["ticket_id", "status", "attempts", "failure_reason",
                               "issue_type", "urgency"]).to_csv(
        "outputs/extraction_results.csv", index=False)

    # extraction_quality.json: does the extracted issue_type agree with the ticket's own category?
    agree = [r["result"]["issue_type"] == CATEGORY_TO_ISSUE[c]
             for r, c in zip(results_for_2, categories) if r["status"] == "accepted"]
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump({"accepted": len(agree),
                   "issue_type_agreement": round(sum(agree) / len(agree), 4)}, f, indent=2)
    print(pd.read_csv("outputs/extraction_tradeoff.csv").to_string(index=False))


if __name__ == "__main__":
    main()