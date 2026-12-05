"""Part C, Task 5: Chart-drawing functions returning matplotlib Figures (Agg backend, never saved)."""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    """Mean closed-ticket resolution hours across the four metro cities."""
    closed = tickets[
        tickets["resolution_hours"].notna() & tickets["city"].isin(METRO_CITIES)
    ].copy()
    closed["resolution_hours"] = closed["resolution_hours"].astype(float)
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values, color="#1f77b4")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Metro City")
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(
        f"Hyderabad averages {means['Hyderabad']:.1f}h vs Bengaluru {means['Bengaluru']:.1f}h across 4 metro cities"
    )
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    """Distribution of closed-ticket resolution hours."""
    closed = tickets[tickets["resolution_hours"].notna()].copy()
    vals = closed["resolution_hours"].astype(float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=30, color="#2ca02c", edgecolor="white")
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Closed Tickets")
    ax.set_title(
        f"Closed-ticket resolution hours are right-skewed (mean {vals.mean():.2f}h, median {vals.median():.1f}h)"
    )
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    """Correlation matrix of numeric columns in subscriber_features.csv."""
    num_df = features.select_dtypes(include="number").copy()
    corr = num_df.corr()

    churn_corr = corr["churned"].drop("churned")
    top_feat = churn_corr.abs().idxmax()
    top_val = churn_corr[top_feat]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(
        f"Feature correlation matrix (strongest with churned: {top_feat} at {top_val:.2f})"
    )
    return fig