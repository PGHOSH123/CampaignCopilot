"""Load the cleaned data into SQLite and run LLM-written SQL safely (read-only)."""
import sqlite3
import time

import pandas as pd

from config import settings

SCHEMA = """Tables (all data is synthetic):
campaign_summary(campaign_id, channel, objective, offer, start_date, end_date, impressions, clicks,
  conversions, cost_inr, revenue_inr, ctr, conversion_rate, cpa_inr, roi)
interactions(campaign_id, variant, impressions, clicks, conversions, cost_inr, revenue_inr)
customers(industry, region, employees, tenure_months, monthly_spend_inr, monthly_transactions,
  digital_logins, products_held)
channel values: Email, LinkedIn, Search, Webinar, Direct Mail. variant values: A, B.
For a ratio across several rows, divide sums (for example SUM(cost_inr)*1.0/SUM(conversions)); never average ratios."""

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}


def authorizer(action, table, column, *_):
    if action not in ALLOWED:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ and column == "customer_id":
        return sqlite3.SQLITE_DENY  # reports must not list individual customers
    return sqlite3.SQLITE_OK


def ensure_data():
    """Create the data on first run (the data folder is not stored in Git)."""
    if not (settings.PROCESSED_DIR / "campaign_summary.csv").exists():
        from data_pipeline import generate_data, preprocess
        generate_data.main()
        preprocess.main()


def run_sql(sql, max_rows=50):
    """Run one SELECT on a fresh in-memory database and return a DataFrame."""
    ensure_data()
    con = sqlite3.connect(":memory:")
    try:
        for name in ("campaign_summary", "interactions", "customers"):
            pd.read_csv(settings.PROCESSED_DIR / f"{name}.csv").to_sql(name, con, index=False)
        con.set_authorizer(authorizer)
        deadline = time.monotonic() + 3
        con.set_progress_handler(lambda: time.monotonic() > deadline, 1000)
        cursor = con.execute(sql)
        if cursor.description is None:
            raise ValueError("Only SELECT queries are allowed.")
        return pd.DataFrame(cursor.fetchmany(max_rows), columns=[d[0] for d in cursor.description])
    finally:
        con.close()
