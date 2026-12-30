import numpy as np
import pandas as pd

from data_pipeline import generate_data as gen
from data_pipeline import preprocess as pre


def build(seed=1):
    rng = np.random.default_rng(seed)
    customers = gen.make_customers(rng, n=400)
    campaigns = gen.make_campaigns(rng, n=5)
    interactions = gen.make_interactions(rng, customers, campaigns, per_campaign=100)
    return rng, customers, campaigns, interactions


def test_same_seed_gives_same_data():
    pd.testing.assert_frame_equal(build()[3], build()[3])


def test_funnel_is_logical():
    interactions = build()[3]
    assert (interactions.clicks <= interactions.impressions).all()
    assert (interactions.conversions <= interactions.clicks).all()


def test_cleaning_repairs_injected_problems():
    rng, customers, _, interactions = build()
    dirty_customers, dirty_interactions = gen.add_quality_problems(rng, customers, interactions)
    clean_c = pre.clean_customers(dirty_customers)
    clean_i = pre.clean_interactions(dirty_interactions)
    assert clean_c.monthly_spend_inr.notna().all()
    assert set(clean_c.region) <= set(gen.REGIONS)
    assert len(clean_i) == len(interactions)


def test_summary_preserves_totals():
    _, _, campaigns, interactions = build()
    summary = pre.campaign_summary(interactions, campaigns)
    assert len(summary) == len(campaigns)
    assert summary.clicks.sum() == interactions.clicks.sum()
    assert summary.ctr.between(0, 1).all()
