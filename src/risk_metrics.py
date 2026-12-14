import numpy as np
import pandas as pd


def summarize_portfolio_kpis(df: pd.DataFrame, scenarios: list[dict]) -> dict:
    """Compute top-level credit risk KPIs including baseline and stressed Expected Loss."""
    total_ead = float(df["ead_amt"].sum())
    base_el = float(df["expected_loss"].sum())

    kpis = {
        "reporting_rows": int(len(df)),
        "unique_loans": int(df["loan_id"].nunique()),
        "total_ead": round(total_ead, 2),
        "baseline_el": round(base_el, 2),
        "el_rate_pct": round((base_el / total_ead * 100) if total_ead > 0 else 0.0, 2),
        "delinquency_30p_rate_pct": round(float(df["is_delinquent_30p"].mean() * 100), 2),
        "writeoff_rate_pct": round(float(df["writeoff_flag"].mean() * 100), 2),
    }

    for sc in scenarios:
        col_name = "el_" + sc["scenario_name"].lower().replace(" ", "_")
        if col_name in df.columns:
            kpis[f"{col_name}_total"] = round(float(df[col_name].sum()), 2)

    return kpis


def build_dpd_bucket_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize loan volume, EAD, average PD, and Expected Loss by DPD delinquency bucket."""
    bucket_order = ["Current (0)", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ / NPL"]

    summary = (
        df.groupby("dpd_bucket", as_index=False)
        .agg(
            loan_records=("loan_id", "count"),
            total_ead=("ead_amt", "sum"),
            avg_pd=("pd_est", "mean"),
            expected_loss=("expected_loss", "sum"),
        )
    )
    summary["dpd_bucket"] = pd.Categorical(summary["dpd_bucket"], categories=bucket_order, ordered=True)
    summary = summary.sort_values("dpd_bucket").reset_index(drop=True)
    summary["dpd_bucket"] = summary["dpd_bucket"].astype(str)
    summary["ead_share_pct"] = np.where(
        summary["total_ead"].sum() > 0,
        (summary["total_ead"] / summary["total_ead"].sum() * 100).round(2),
        0.0,
    )
    return summary.round({"total_ead": 2, "avg_pd": 4, "expected_loss": 2})
def build_vintage_cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize portfolio performance and Expected Loss by origination vintage and product."""
    summary = (
        df.groupby(["vintage_month", "product_type"], as_index=False)
        .agg(
            loan_records=("loan_id", "count"),
            unique_loans=("loan_id", "nunique"),
            total_ead=("ead_amt", "sum"),
            avg_pd=("pd_est", "mean"),
            delinquency_30p_rate=("is_delinquent_30p", "mean"),
            expected_loss=("expected_loss", "sum"),
        )
        .sort_values(["vintage_month", "product_type"])
        .reset_index(drop=True)
    )
    return summary.round({
        "total_ead": 2,
        "avg_pd": 4,
        "delinquency_30p_rate": 4,
        "expected_loss": 2,
    })


def build_product_risk_summary(df: pd.DataFrame, scenarios: list[dict]) -> pd.DataFrame:
    """Compare credit risk and baseline vs. stressed Expected Loss across product lines."""
    summary = (
        df.groupby("product_type", as_index=False)
        .agg(
            unique_loans=("loan_id", "nunique"),
            avg_credit_score=("credit_score", "mean"),
            total_ead=("ead_amt", "sum"),
            delinquency_30p_rate=("is_delinquent_30p", "mean"),
            writeoff_rate=("writeoff_flag", "mean"),
            baseline_el=("expected_loss", "sum"),
        )
        .sort_values("baseline_el", ascending=False)
        .reset_index(drop=True)
    )

    for sc in scenarios:
        col_name = "el_" + sc["scenario_name"].lower().replace(" ", "_")
        if col_name in df.columns:
            sc_totals = df.groupby("product_type", as_index=False)[col_name].sum()
            summary = summary.merge(sc_totals, on="product_type", how="left")

    return summary.round({
        "avg_credit_score": 1,
        "total_ead": 2,
        "delinquency_30p_rate": 4,
        "writeoff_rate": 4,
        "baseline_el": 2,
    })