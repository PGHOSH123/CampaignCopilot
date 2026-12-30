"""Clean the raw CSV files and add features.

Run from the project root:
    python -m data_pipeline.preprocess
"""
import numpy as np
import pandas as pd

from config import settings


def clean_customers(df):
    """Fix text formatting and fill missing spend with the industry median."""
    df = df.drop_duplicates(subset="customer_id").copy()
    df["region"] = df["region"].str.strip().str.title()
    df["spend_was_missing"] = df["monthly_spend_inr"].isna().astype(int)
    industry_median = df.groupby("industry")["monthly_spend_inr"].transform("median")
    df["monthly_spend_inr"] = df["monthly_spend_inr"].fillna(industry_median)
    # Features: log shrinks a long right tail; the ratio describes typical ticket size.
    df["log_spend"] = np.log1p(df["monthly_spend_inr"])
    df["spend_per_transaction"] = df["monthly_spend_inr"] / df["monthly_transactions"].clip(lower=1)
    return df.reset_index(drop=True)


def clean_interactions(df):
    """Remove repeated rows and reject impossible funnel values."""
    df = df.drop_duplicates(subset=["campaign_id", "customer_id"])
    valid = (df["clicks"] <= df["impressions"]) & (df["conversions"] <= df["clicks"]) & (df["cost_inr"] >= 0)
    return df[valid].reset_index(drop=True)


def campaign_summary(interactions, campaigns):
    """One row per campaign with CTR, conversion rate, cost per acquisition and ROI."""
    totals = interactions.groupby("campaign_id", as_index=False)[
        ["impressions", "clicks", "conversions", "cost_inr", "revenue_inr"]].sum()
    out = campaigns.merge(totals, on="campaign_id", validate="one_to_one")
    out["ctr"] = out["clicks"] / out["impressions"]
    out["conversion_rate"] = out["conversions"] / out["clicks"].replace(0, np.nan)
    out["cpa_inr"] = out["cost_inr"] / out["conversions"].replace(0, np.nan)
    out["roi"] = (out["revenue_inr"] - out["cost_inr"]) / out["cost_inr"]
    return out


def main():
    customers = clean_customers(pd.read_csv(settings.RAW_DIR / "customers.csv"))
    campaigns = pd.read_csv(settings.RAW_DIR / "campaigns.csv", parse_dates=["start_date", "end_date"])
    interactions = clean_interactions(pd.read_csv(settings.RAW_DIR / "interactions.csv"))

    settings.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    customers.to_csv(settings.PROCESSED_DIR / "customers.csv", index=False)
    interactions.to_csv(settings.PROCESSED_DIR / "interactions.csv", index=False)
    summary = campaign_summary(interactions, campaigns)
    summary.to_csv(settings.PROCESSED_DIR / "campaign_summary.csv", index=False)
    print(f"customers: {len(customers):,} | interactions: {len(interactions):,} | campaigns: {len(summary)}")


if __name__ == "__main__":
    main()
