import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_dpd_ead_and_el(dpd_df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot Exposure at Default (EAD) by delinquency bucket with Expected Loss annotations."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    sns.barplot(
        data=dpd_df,
        x="dpd_bucket",
        y="total_ead",
        hue="dpd_bucket",
        palette="Blues_d",
        legend=False,
        ax=ax,
    )
    for idx, row in dpd_df.reset_index(drop=True).iterrows():
        ax.text(
            idx,
            row["total_ead"],
            f"EL: {row['expected_loss']:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=12,
        )

    ax.set_title("EAD & Expected Loss by DPD Bucket")
    ax.set_xlabel("Delinquency Bucket")
    ax.set_ylabel("Total EAD")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    return fig, ax


def plot_product_stress_comparison(
    product_df: pd.DataFrame,
    scenarios: list[dict],
) -> tuple[plt.Figure, plt.Axes]:
    """Compare baseline and stressed Expected Loss across product lines."""
    value_cols = ["baseline_el"] + [
        "el_" + sc["scenario_name"].lower().replace(" ", "_") for sc in scenarios
    ]
    available_cols = [c for c in value_cols if c in product_df.columns]

    melted = product_df.melt(
        id_vars="product_type",
        value_vars=available_cols,
        var_name="scenario",
        value_name="expected_loss",
    )

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    sns.barplot(
        data=melted,
        x="product_type",
        y="expected_loss",
        hue="scenario",
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Expected Loss Across Stress Scenarios by Product")
    ax.set_xlabel("Product Type")
    ax.set_ylabel("Expected Loss")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    return fig, ax
def plot_vintage_delinquency_trend(vintage_df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Plot 30+ DPD delinquency rate across origination vintages by product."""
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    sns.lineplot(
        data=vintage_df,
        x="vintage_month",
        y="delinquency_30p_rate",
        hue="product_type",
        marker="o",
        linewidth=2,
        ax=ax,
    )
    ax.set_title("30+ DPD Delinquency Rate by Vintage Cohort")
    ax.set_xlabel("Origination Vintage Month")
    ax.set_ylabel("30+ DPD Rate")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(title="Product", loc="best")
    plt.tight_layout()
    return fig, ax


def plot_credit_score_by_bucket(df: pd.DataFrame) -> tuple[plt.Figure, plt.Axes]:
    """Compare credit score distributions across DPD delinquency buckets."""
    bucket_order = ["Current (0)", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ / NPL"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    sns.boxplot(
        data=df,
        x="dpd_bucket",
        y="credit_score",
        hue="dpd_bucket",
        order=bucket_order,
        hue_order=bucket_order,
        palette="coolwarm",
        legend=False,
        ax=ax,
    )
    ax.set_title("Credit Score Distribution by DPD Bucket")
    ax.set_xlabel("Delinquency Bucket")
    ax.set_ylabel("Credit Score")
    ax.tick_params(axis="x", rotation=20)
    plt.tight_layout()
    return fig, ax