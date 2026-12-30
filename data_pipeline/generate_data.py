"""Create SYNTHETIC marketing data for a fictional B2B card company.

Nothing here comes from any real company. Run from the project root:
    python -m data_pipeline.generate_data
"""
import numpy as np
import pandas as pd

from config import settings

INDUSTRIES = ["Retail", "Manufacturing", "IT Services", "Healthcare", "Logistics", "Hospitality"]
REGIONS = ["North", "South", "East", "West"]
CHANNELS = ["Email", "LinkedIn", "Search", "Webinar", "Direct Mail"]
OBJECTIVES = ["Acquisition", "Engagement", "Cross-sell"]
OFFERS = ["Fee Waiver", "Bonus Points", "Cashback", "Expense Tool Trial"]

# Planted effects. Later models should recover these; they are NOT real-world findings.
CHANNEL_CLICK = {"Email": 0.00, "LinkedIn": -0.20, "Search": 0.35, "Webinar": 0.15, "Direct Mail": -0.45}
CHANNEL_COST = {"Email": 0.8, "LinkedIn": 6.0, "Search": 4.5, "Webinar": 9.0, "Direct Mail": 12.0}  # per impression, INR
OFFER_CONVERT = {"Fee Waiver": 0.30, "Bonus Points": 0.00, "Cashback": 0.15, "Expense Tool Trial": -0.15}


def sigmoid(x):
    """Turn any number into a probability between 0 and 1."""
    return 1 / (1 + np.exp(-x))


def make_customers(rng, n=settings.N_CUSTOMERS):
    """One row per business customer, drawn from three hidden behaviour profiles."""
    profile = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])  # small, growing, large
    spend = rng.lognormal(mean=np.array([11.0, 12.4, 13.6])[profile], sigma=0.45)
    transactions = rng.poisson(np.array([18, 55, 140])[profile])
    logins = rng.poisson(np.array([4, 14, 9])[profile])
    return pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "industry": rng.choice(INDUSTRIES, n),
        "region": rng.choice(REGIONS, n),
        "employees": np.maximum(1, rng.lognormal(np.array([2.5, 4.0, 5.8])[profile], 0.5).astype(int)),
        "tenure_months": rng.integers(1, 121, n),
        "monthly_spend_inr": spend.round(2),
        "monthly_transactions": transactions,
        "digital_logins": logins,
        "products_held": 1 + rng.binomial(3, np.array([0.15, 0.4, 0.65])[profile]),
    })


def make_campaigns(rng, n=settings.N_CAMPAIGNS):
    """One row per campaign, spread over 2025 and 2026."""
    starts = pd.to_datetime("2025-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 640, n)), unit="D")
    return pd.DataFrame({
        "campaign_id": [f"CMP{i:03d}" for i in range(1, n + 1)],
        "channel": [CHANNELS[i % len(CHANNELS)] for i in range(n)],
        "objective": rng.choice(OBJECTIVES, n),
        "offer": rng.choice(OFFERS, n),
        "start_date": starts,
        "end_date": starts + pd.to_timedelta(rng.integers(14, 46, n), unit="D"),
    })


def make_interactions(rng, customers, campaigns, per_campaign=settings.CUSTOMERS_PER_CAMPAIGN):
    """One row per (campaign, customer): the marketing funnel and its cost."""
    frames = []
    for camp in campaigns.itertuples(index=False):
        cust = customers.iloc[rng.choice(len(customers), per_campaign, replace=False)]
        variant = rng.choice(["A", "B"], per_campaign)  # random A/B assignment
        impressions = 1 + rng.poisson(3, per_campaign)
        engaged = (cust["digital_logins"].to_numpy() - 9) / 10
        p_click = sigmoid(-1.9 + CHANNEL_CLICK[camp.channel] + 0.6 * engaged + 0.15 * (variant == "B"))
        clicks = rng.binomial(impressions, p_click * 0.6)
        p_convert = sigmoid(-2.3 + OFFER_CONVERT[camp.offer] + 0.35 * (cust["products_held"].to_numpy() - 2)
                            + 0.006 * (cust["tenure_months"].to_numpy() - 60))
        converted = ((clicks > 0) & (rng.random(per_campaign) < p_convert)).astype(int)
        cost = impressions * CHANNEL_COST[camp.channel] * rng.uniform(0.85, 1.15, per_campaign)
        revenue = converted * cust["monthly_spend_inr"].to_numpy() * 0.005 * rng.uniform(0.5, 1.5, per_campaign)
        frames.append(pd.DataFrame({
            "campaign_id": camp.campaign_id,
            "customer_id": cust["customer_id"].to_numpy(),
            "variant": variant,
            "impressions": impressions,
            "clicks": clicks,
            "conversions": converted,
            "cost_inr": cost.round(2),
            "revenue_inr": revenue.round(2),
        }))
    return pd.concat(frames, ignore_index=True)


def add_quality_problems(rng, customers, interactions):
    """Deliberately dirty the data so that preprocessing has real work to do."""
    customers = customers.copy()
    customers.loc[rng.choice(len(customers), 90, replace=False), "monthly_spend_inr"] = np.nan
    messy = rng.choice(len(customers), 150, replace=False)
    customers.loc[messy, "region"] = "  " + customers.loc[messy, "region"].str.upper()
    duplicates = interactions.sample(200, random_state=settings.RANDOM_SEED)
    return customers, pd.concat([interactions, duplicates], ignore_index=True)


def write_documents(campaigns, interactions):
    """Write business documents whose numbers are computed from the data, so they agree with it."""
    merged = interactions.merge(campaigns, on="campaign_id")
    totals = merged.groupby("channel")[["impressions", "clicks", "conversions", "cost_inr", "revenue_inr"]].sum()
    lines = ["# Channel Performance Report (SYNTHETIC)", "",
             "Covers all fictional campaigns starting in 2025 and 2026.", ""]
    for channel, row in totals.iterrows():
        lines += [f"## {channel}", "",
                  f"{channel} delivered {int(row.impressions):,} impressions, {int(row.clicks):,} clicks "
                  f"and {int(row.conversions):,} conversions. Click-through rate was "
                  f"{row.clicks / row.impressions:.2%}. Spend was INR {row.cost_inr:,.0f}, "
                  f"or INR {row.cost_inr / row.conversions:,.0f} per conversion.", ""]
    settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    (settings.DOCUMENTS_DIR / "channel_performance_report.md").write_text("\n".join(lines), encoding="utf-8")
    strategy = """# Marketing Strategy Guidelines (SYNTHETIC)

## Experimentation
Every new offer must be tested with random A/B assignment before wider rollout.
Each test states one primary metric and its minimum sample size before launch.

## Budget
No single channel may receive more than 40 percent of quarterly spend.
Changes to budget allocation require review by a human marketing manager.

## Customer Contact
A business customer should receive no more than two campaigns in any 30-day period.

## Data Use
Analysts must use aggregated results in reports and must not list individual customers.
"""
    (settings.DOCUMENTS_DIR / "marketing_strategy.md").write_text(strategy, encoding="utf-8")


def main():
    rng = np.random.default_rng(settings.RANDOM_SEED)
    customers = make_customers(rng)
    campaigns = make_campaigns(rng)
    interactions = make_interactions(rng, customers, campaigns)
    write_documents(campaigns, interactions)
    customers, interactions = add_quality_problems(rng, customers, interactions)

    settings.RAW_DIR.mkdir(parents=True, exist_ok=True)
    customers.to_csv(settings.RAW_DIR / "customers.csv", index=False)
    campaigns.to_csv(settings.RAW_DIR / "campaigns.csv", index=False)
    interactions.to_csv(settings.RAW_DIR / "interactions.csv", index=False)
    print(f"customers: {len(customers):,} | campaigns: {len(campaigns)} | interactions: {len(interactions):,}")


if __name__ == "__main__":
    main()
