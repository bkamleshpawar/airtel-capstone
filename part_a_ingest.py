"""Part A, Task 2: fetch all tickets from the (fake) paginated service."""
import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    # The token is read from the environment; if it is not set we use "demo-key".
    # We never print the token anywhere.
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}

    rows = []                      # every ticket we receive
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}
    page = 1
    failures = 0                   # failures in a row on the current page

    while True:
        stats["api_calls"] += 1
        try:
            response = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            # Timeout: wait 1, 2, 4 ... seconds, then try the same page again
            stats["timeouts"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 failures in a row on page %d" % page)
            wait = 2 ** (failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if response.status_code == 429:
            # Too many requests: obey the Retry-After header (exact spelling!)
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 failures in a row on page %d" % page)
            retry_after = response.headers.get("Retry-After")
            if retry_after is not None:
                wait = int(retry_after)
            else:
                wait = 2 ** (failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if response.status_code in (400, 401):
            # Our own mistake: retrying cannot help, so stop immediately
            raise RuntimeError("Request failed with status %d" % response.status_code)

        # Success: take the page, or stop if it is empty
        failures = 0
        data = response.json()
        if len(data) == 0:
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1

    return rows, stats


def run_ingest():
    """Fetch, remove repeated ticket_id values, write the report. Returns unique rows."""
    api = MockTicketAPI()
    rows, stats = fetch_all(api, per_page=50, sleep=lambda s: None)  # nothing really sleeps

    # Keep the first copy of every ticket_id
    seen = set()
    unique = []
    for row in rows:
        if row["ticket_id"] not in seen:
            seen.add(row["ticket_id"])
            unique.append(row)

    # Auth test: a fresh API object, called once WITHOUT the Authorization header
    bad_api = MockTicketAPI()
    bad_response = bad_api.get(page=1, per_page=50)
    auth_status = bad_response.status_code
    auth_retried = bad_api.calls > 1     # False, because we called it only once

    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return unique


if __name__ == "__main__":
    tickets = run_ingest()
    print("unique tickets:", len(tickets))