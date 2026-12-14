from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd


def prepare_sample_sources(data_dir: Path, seed: int = 2026) -> dict[str, Path]:
    """Create realistic multi-source files (CSV, SQLite DB, JSON) inside data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    csv_path = data_dir / "loans_origination.csv"
    db_path = data_dir / "servicing_ledger.db"
    json_path = data_dir / "stress_scenarios.json"

    n_loans = 120
    loans = pd.DataFrame({
        "loan_id": np.arange(10001, 10001 + n_loans),
        "origination_date": rng.choice(pd.date_range("2025-01-01", "2026-06-01", freq="ME"), size=n_loans),
        "product_type": rng.choice(["Personal", "Auto", "SME", "Credit Card"], size=n_loans, p=[0.30, 0.25, 0.20, 0.25]),
        "credit_score": np.round(rng.normal(loc=680, scale=65, size=n_loans), 0),
        "loan_amount": np.round(rng.gamma(shape=3.5, scale=8500.0, size=n_loans), 2),
        "interest_rate_pct": np.round(rng.uniform(7.5, 24.0, size=n_loans), 2),
        "lgd_pct": np.round(rng.uniform(0.25, 0.65, size=n_loans), 2),
    })

    # Inject messy origination issues
    loans.loc[rng.choice(n_loans, size=8, replace=False), "credit_score"] = np.nan
    loans.loc[rng.choice(n_loans, size=4, replace=False), "loan_amount"] = -1500.0
    loans = pd.concat([loans, loans.iloc[[0, 5]]], ignore_index=True)
    loans.to_csv(csv_path, index=False)

    # Monthly servicing records in SQLite
    rows = []
    for lid in range(10001, 10001 + n_loans):
        for rmonth in ["2026-07-31", "2026-08-31", "2026-09-30"]:
            dpd = int(rng.choice([0, 0, 0, 15, 35, 65, 95, -5], p=[0.55, 0.10, 0.05, 0.10, 0.08, 0.06, 0.04, 0.02]))
            ead = round(float(rng.uniform(2000, 45000)), 2) if rng.random() > 0.03 else np.nan
            pd_val = round(float(np.clip(0.02 + dpd * 0.002 + rng.normal(0, 0.015), 0.005, 0.85)), 4)
            rows.append((lid, rmonth, dpd, ead, pd_val, int(dpd >= 90)))

    servicing = pd.DataFrame(
        rows,
        columns=["loan_id", "reporting_month", "dpd_days", "ead_amt", "pd_est", "writeoff_flag"],
    )
    servicing = pd.concat([servicing, servicing.iloc[[1, 12]]], ignore_index=True)

    with sqlite3.connect(db_path) as conn:
        servicing.to_sql("monthly_servicing", conn, if_exists="replace", index=False)

    scenarios = [
        {"scenario_name": "Base Case", "pd_multiplier": 1.0, "lgd_add_on": 0.0},
        {"scenario_name": "Mild Downturn", "pd_multiplier": 1.35, "lgd_add_on": 0.05},
        {"scenario_name": "Severe Shock", "pd_multiplier": 1.85, "lgd_add_on": 0.12},
    ]
    json_path.write_text(json.dumps(scenarios, indent=2), encoding="utf-8")

    return {"csv": csv_path, "db": db_path, "json": json_path}
def load_multi_source_raw(paths: dict[str, Path]) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Load origination CSV, servicing SQLite table, and macro stress JSON."""
    loans_raw = pd.read_csv(paths["csv"])

    with sqlite3.connect(paths["db"]) as conn:
        servicing_raw = pd.read_sql("SELECT * FROM monthly_servicing", conn)

    scenarios = json.loads(paths["json"].read_text(encoding="utf-8"))
    return loans_raw, servicing_raw, scenarios


def audit_and_merge_sources(loans_raw: pd.DataFrame, servicing_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit raw issues across sources and merge monthly servicing with loan master data."""
    audit = {
        "loans_raw_rows": int(len(loans_raw)),
        "servicing_raw_rows": int(len(servicing_raw)),
        "loan_duplicates": int(loans_raw.duplicated().sum()),
        "servicing_duplicates": int(servicing_raw.duplicated().sum()),
        "missing_credit_score": int(loans_raw["credit_score"].isna().sum()),
        "negative_loan_amount": int((loans_raw["loan_amount"] < 0).sum()),
        "missing_ead_amt": int(servicing_raw["ead_amt"].isna().sum()),
        "negative_dpd_days": int((servicing_raw["dpd_days"] < 0).sum()),
    }

    loans_dedup = loans_raw.drop_duplicates(subset=["loan_id"], keep="first").copy()
    servicing_dedup = servicing_raw.drop_duplicates().copy()

    merged = pd.merge(servicing_dedup, loans_dedup, on="loan_id", how="left")
    audit["merged_rows"] = int(len(merged))
    return merged, audit

def clean_and_engineer_portfolio(
    merged_df: pd.DataFrame,
    scenarios: list[dict],
    audit: dict,
) -> tuple[pd.DataFrame, dict]:
    """Sanitize invalid fields, impute missing values, engineer risk buckets, and compute Expected Loss."""
    df = (
        merged_df.assign(
            origination_date=lambda d: pd.to_datetime(d["origination_date"]),
            reporting_month=lambda d: pd.to_datetime(d["reporting_month"]),
            loan_amount=lambda d: d["loan_amount"].where(d["loan_amount"] >= 0, np.nan),
            dpd_days=lambda d: d["dpd_days"].where(d["dpd_days"] >= 0, np.nan),
        )
        .sort_values(["loan_id", "reporting_month"])
        .reset_index(drop=True)
    )

    df["credit_score"] = (
        df["credit_score"]
        .fillna(df.groupby("product_type")["credit_score"].transform("median"))
        .fillna(df["credit_score"].median())
        .round(0)
    )
    df["loan_amount"] = (
        df["loan_amount"]
        .fillna(df.groupby("product_type")["loan_amount"].transform("median"))
        .fillna(df["loan_amount"].median())
        .round(2)
    )
    df["ead_amt"] = (
        df["ead_amt"]
        .fillna(df.groupby(["product_type", "reporting_month"])["ead_amt"].transform("median"))
        .fillna(df["ead_amt"].median())
        .round(2)
    )
    df["dpd_days"] = (
        df["dpd_days"]
        .fillna(df.groupby("product_type")["dpd_days"].transform("median"))
        .fillna(0.0)
        .round(0)
    )

    df = df.assign(
        vintage_month=lambda d: d["origination_date"].dt.to_period("M").astype(str),
        months_on_book=lambda d: (
            (d["reporting_month"].dt.year - d["origination_date"].dt.year) * 12
            + (d["reporting_month"].dt.month - d["origination_date"].dt.month)
        ).clip(lower=0),
        dpd_bucket=lambda d: pd.cut(
            d["dpd_days"],
            bins=[-1, 0, 30, 60, 90, 9999],
            labels=["Current (0)", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ / NPL"],
        ).astype(str),
        is_delinquent_30p=lambda d: (d["dpd_days"] >= 30).astype(int),
        expected_loss=lambda d: (d["ead_amt"] * d["pd_est"] * d["lgd_pct"]).round(2),
    )

    for sc in scenarios:
        col_name = "el_" + sc["scenario_name"].lower().replace(" ", "_")
        stressed_pd = np.clip(df["pd_est"] * sc["pd_multiplier"], 0.0, 1.0)
        stressed_lgd = np.clip(df["lgd_pct"] + sc["lgd_add_on"], 0.0, 1.0)
        df[col_name] = (df["ead_amt"] * stressed_pd * stressed_lgd).round(2)

    audit["clean_rows"] = int(len(df))
    audit["remaining_nans"] = int(df.isna().sum().sum())
    return df, audit