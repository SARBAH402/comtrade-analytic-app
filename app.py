import streamlit as st

from src.data_loader import load_dashboard_data
from src.tab_audit import render_audit_tab
from src.tab_decisions import render_decisions_tab
from src.tab_overview import render_overview_tab
from src.tab_predictor import render_predictor_tab

st.set_page_config(
    page_title="Global Trade Risk & Logistics Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
    }
    [data-testid="stMetricLabel"] {
        justify-content: center;
        width: 100%;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 0.85rem;
        text-align: center;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        justify-content: center;
        width: 100%;
    }
    [data-testid="stMetricDelta"] {
        justify-content: center;
        font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

df = load_dashboard_data()

st.title("Global Trade Risk & Logistics Intelligence")
st.caption(
    "UN Comtrade Analytics & ML Decision Platform  •  "
    "11 Reporting Markets  •  9 Strategic HS4 Commodities  •  2018–2023 (72 Months)"
)

with st.sidebar:
    st.header("Trade Scope Filters")

    markets = sorted(df["market"].dropna().unique().tolist())
    selected_markets = st.multiselect("Market (Reporting Country)", markets, placeholder="All markets")

    partners = sorted(df["partner_country"].dropna().unique().tolist())
    selected_partners = st.multiselect("Trade Partner", partners, placeholder="All partners")

    years = ["All (2018–2023)"] + sorted(df["trade_year"].unique().tolist(), reverse=True)
    selected_year = st.selectbox("Year", years, index=0)

    flow_choice = st.radio("Flow Type", ["All", "Export", "Import"], horizontal=True)

    st.divider()
    st.caption("Architecture: MotherDuck Gold View → Hugging Face Parquet → Local DuckDB")

df_no_year = df.copy()
if selected_markets:
    df_no_year = df_no_year[df_no_year["market"].isin(selected_markets)]
if selected_partners:
    df_no_year = df_no_year[df_no_year["partner_country"].isin(selected_partners)]
if flow_choice != "All":
    df_no_year = df_no_year[df_no_year["trade_flow"] == flow_choice]

df_filtered = (
    df_no_year
    if selected_year == "All (2018–2023)"
    else df_no_year[df_no_year["trade_year"] == int(selected_year)]
)

with st.sidebar:
    st.caption(f"Active records: **{len(df_filtered):,}** / {len(df):,}")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Executive Overview",
        "2. Live Predictor",
        "3. Decision Engine",
        "4. Model Audit & Architecture",
    ]
)

with tab1:
    render_overview_tab(df_filtered, df_no_year, str(selected_year))

with tab2:
    render_predictor_tab()

with tab3:
    render_decisions_tab()

with tab4:
    render_audit_tab()