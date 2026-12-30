"""Unsupervised learning: group customers by behaviour with K-means."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["monthly_spend_inr", "monthly_transactions", "digital_logins", "products_held", "employees"]


def segment(customers, k_values=range(2, 7), seed=42):
    """Choose k with the best silhouette score; return labels, a profile table and all scores."""
    X = customers[FEATURES].astype(float).copy()
    for column in ["monthly_spend_inr", "monthly_transactions", "employees"]:
        X[column] = np.log1p(X[column])  # reduce long right tails
    X = StandardScaler().fit_transform(X)    # give every feature equal weight
    fits, scores = {}, {}
    for k in k_values:
        fits[k] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X)
        scores[k] = float(silhouette_score(X, fits[k]))
    best = max(scores, key=scores.get)
    labels = fits[best]
    profile = customers.assign(segment=labels).groupby("segment")[FEATURES].mean().round(1)
    profile.insert(0, "customers", np.bincount(labels))
    return labels, profile.reset_index(), scores
