from pathlib import Path
import streamlit as st
from src.charts import (
    plot_credit_score_by_bucket,
    plot_dpd_ead_and_el,
    plot_product_stress_comparison,
    plot_vintage_delinquency_trend,
)
from src.data_prep import (
    audit_and_merge_sources,
    clean_and_engineer_portfolio,
    load_multi_source_raw,
    prepare_sample_sources,
)
from src.risk_metrics import (
    build_dpd_bucket_summary,
    build_product_risk_summary,
    build_vintage_cohort_summary,
    summarize_portfolio_kpis,
)

st.set_page_config(page_title="Credit Portfolio Risk Workbench", layout="wide")


@st.cache_data
def get_portfolio_data():
    base_dir = Path(__file__).resolve().parent
    paths = prepare_sample_sources(base_dir / "data", seed=2026)
    loans_raw, servicing_raw, scenarios = load_multi_source_raw(paths)
    merged, audit = audit_and_merge_sources(loans_raw, servicing_raw)
    clean_df, audit = clean_and_engineer_portfolio(merged, scenarios, audit)
    return clean_df, scenarios, audit


df, scenarios, audit = get_portfolio_data()

st.title("Credit Portfolio Delinquency, Vintage & Expected Loss Risk Workbench")
st.caption("Financial Risk Analytics • Multi-Source Data (CSV + SQLite + JSON)")

st.sidebar.header("Portfolio Filters")
products = sorted(df["product_type"].unique())
vintages = sorted(df["vintage_month"].unique())
buckets = ["Current (0)", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ / NPL"]

sel_products = st.sidebar.multiselect("Product Type", products, default=products)
sel_vintages = st.sidebar.multiselect("Vintage Month", vintages, default=vintages)
sel_buckets = st.sidebar.multiselect("DPD Bucket", buckets, default=buckets)

sub = df[
    df["product_type"].isin(sel_products)
    & df["vintage_month"].isin(sel_vintages)
    & df["dpd_bucket"].isin(sel_buckets)
]

if sub.empty:
    st.warning("No loan records match the current sidebar filters.")
    st.stop()

kpis = summarize_portfolio_kpis(sub, scenarios)
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total EAD", f"${kpis['total_ead']:,.0f}")
c2.metric("Baseline Expected Loss", f"${kpis['baseline_el']:,.0f}")
c3.metric("30+ DPD Rate", f"{kpis['delinquency_30p_rate_pct']:.2f}%")
c4.metric("EL Rate (% EAD)", f"{kpis['el_rate_pct']:.2f}%")
tab_ov, tab_vis, tab_tbl, tab_code = st.tabs([
    "Overview",
    "Visual Analytics",
    "Risk Tables & Audit",
    "Source Code",
])

with tab_ov:
    st.subheader("Problem")
    st.write(
        "Credit portfolios span multiple origination vintages, delinquency stages (DPD), and product lines while "
        "drawing data from separate origination, servicing, and macro stress sources. Relying on headline averages "
        "can hide cohort deterioration, high-DPD loss concentration, and downside exposure under macro stress."
    )
    st.subheader("Solution")
    st.write(
        "This workbench ingests origination CSV data, SQLite monthly servicing records, and JSON stress scenarios, "
        "cleans and engineers risk features, and lets credit analysts filter across products, vintages, and DPD buckets."
    )
    st.subheader("Process")
    st.markdown(
        "- **1. Multi-Source Load & Audit (`src/data_prep.py`):** Load CSV origination data, SQLite monthly servicing rows, and JSON stress scenarios; audit duplicates, missing values, and negative values; deduplicate loan master records before merging.\n"
        "- **2. Clean & Engineer Risk Features:** Sanitize impossible values, impute missing values by group median, derive `vintage_month` and `dpd_bucket`, and calculate baseline plus stressed Expected Loss ($EL = EAD \\times PD \\times LGD$).\n"
        "- **3. Aggregate, Visualize & Review:** Summarize KPIs, DPD buckets, vintage curves, and product stress exposure (`src/risk_metrics.py` & `src/charts.py`), then inspect tables, data audit metrics, and source code."
    )

with tab_vis:
    dpd_df = build_dpd_bucket_summary(sub)
    prod_df = build_product_risk_summary(sub, scenarios)
    vintage_df = build_vintage_cohort_summary(sub)

    r1_l, r1_r = st.columns(2)
    with r1_l:
        fig, _ = plot_dpd_ead_and_el(dpd_df)
        st.pyplot(fig)
    with r1_r:
        fig, _ = plot_product_stress_comparison(prod_df, scenarios)
        st.pyplot(fig)

    r2_l, r2_r = st.columns(2)
    with r2_l:
        fig, _ = plot_vintage_delinquency_trend(vintage_df)
        st.pyplot(fig)
    with r2_r:
        fig, _ = plot_credit_score_by_bucket(sub)
        st.pyplot(fig)

with tab_tbl:
    st.subheader("DPD Bucket Summary")
    st.dataframe(build_dpd_bucket_summary(sub), use_container_width=True)

    st.subheader("Product Risk & Stress Comparison")
    st.dataframe(build_product_risk_summary(sub, scenarios), use_container_width=True)

    st.subheader("Vintage Cohort Summary")
    st.dataframe(build_vintage_cohort_summary(sub), use_container_width=True)

    st.subheader("Data Quality Audit")
    st.json(audit)

with tab_code:
    selected_mod = st.selectbox(
        "Inspect module",
        ["src/data_prep.py", "src/risk_metrics.py", "src/charts.py"],
    )
    mod_path = Path(__file__).resolve().parent / selected_mod
    st.code(mod_path.read_text(encoding="utf-8"), language="python")