import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_ml_parquet

ACTION_COLORS = {
    "Surge + Volatile: Expand & Hedge Rates": "#F59E0B",
    "Growth + Stable: Lock Forward Contracts": "#10B981",
    "Contraction Alert: Trim Buffer & Spot-Buy": "#EF4444",
    "High Volatility: Dual-Source / Cap Exposure": "#8B5CF6",
    "Stable Baseline: Standard Replenishment": "#2563EB",
}


def _strip_gridlines(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    return fig


def _fmt_usd(value: float) -> str:
    v = abs(value)
    sign = "-" if value < 0 else ""
    if v >= 1e9:
        return f"{sign}${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:.1f}K"
    return f"{sign}${v:,.0f}"


def _short(text: str, limit: int = 22) -> str:
    return text if len(text) <= limit else text[: limit - 2] + "…"


def _render_modal_shift_engine() -> None:
    df = load_ml_parquet("clust_results.parquet").copy()
    df["trade_route"] = df["trade_route"].astype(str)
    df["usd_value"] = np.expm1(df["trade_value"].clip(lower=0.0))

    st.subheader("Air-to-Ocean Modal Shift Optimizer (GMM Clustering)")
    st.caption(
        "Targets air-routed records carrying low unit-density goods (typical of Cluster 1) "
        "where air freight premiums usually erode commodity margins."
    )

    c1, c2, c3 = st.columns(3)
    max_price = c1.slider(
        "Max Unit Price Eligible for Ocean Shift ($/kg)",
        min_value=1.0,
        max_value=50.0,
        value=15.0,
        step=1.0,
        help="Goods priced above this density threshold (such as Gold) stay on Air freight.",
        key="dec_max_price",
    )
    min_val_k = c2.slider(
        "Min Record Value to Audit ($K)", min_value=0, max_value=500, value=25, step=25, key="dec_min_val"
    )
    savings_pct = c3.slider(
        "Assumed Freight Cost Saving (% of Value)",
        min_value=1.0,
        max_value=15.0,
        value=5.0,
        step=0.5,
        help="Illustrative logistics assumption representing typical Air-to-Ocean landed cost reduction.",
        key="dec_savings_pct",
    )

    candidates = df[
        (df["air_freight_pct"] >= 0.5)
        & (df["price_per_kg"] <= max_price)
        & (df["usd_value"] >= min_val_k * 1_000.0)
    ].copy()

    if candidates.empty:
        st.info("No air-freight records match these thresholds. Raise the max unit price or lower the minimum value.")
        return

    candidates["est_savings_usd"] = candidates["usd_value"] * (savings_pct / 100.0)
    route_summary = (
        candidates.groupby("trade_route", as_index=False)
        .agg(
            flagged_records=("usd_value", "count"),
            addressable_usd=("usd_value", "sum"),
            est_savings_usd=("est_savings_usd", "sum"),
            avg_price_kg=("price_per_kg", "mean"),
        )
        .sort_values("est_savings_usd", ascending=False)
    )

    total_air_records = int((df["air_freight_pct"] >= 0.5).sum())
    pct_flagged = (len(candidates) / total_air_records * 100.0) if total_air_records > 0 else 0.0
    short_route = _short(str(route_summary.iloc[0]["trade_route"]))
    top_route_saving = float(route_summary.iloc[0]["est_savings_usd"])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Flagged Air Records", f"{len(candidates):,}", f"{pct_flagged:.1f}% of air records", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Addressable Air Trade", _fmt_usd(float(candidates["usd_value"].sum())), f"{len(route_summary):,} routes affected", delta_color="off")
    with k3:
        with st.container(border=True):
            st.metric("Illustrative Cost Saving", _fmt_usd(float(candidates["est_savings_usd"].sum())), f"At {savings_pct:.1f}% assumed saving")
    with k4:
        with st.container(border=True):
            st.metric("Top Route Saving", _fmt_usd(top_route_saving), short_route, delta_color="off")

    st.divider()
    col_chart, col_table = st.columns([1.05, 1.25], gap="large")

    with col_chart:
        st.markdown("**Top 10 Routes by Estimated Modal-Shift Savings**")
        top10 = route_summary.head(10).sort_values("est_savings_usd", ascending=True)
        fig = go.Figure(
            go.Bar(
                x=top10["est_savings_usd"],
                y=top10["trade_route"],
                orientation="h",
                marker_color="#F59E0B",
                text=[_fmt_usd(v) for v in top10["est_savings_usd"]],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([top10["addressable_usd"], top10["avg_price_kg"], top10["flagged_records"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Est. Savings: $%{x:,.0f}<br>"
                    "Addressable Value: $%{customdata[0]:,.0f}<br>"
                    "Avg Unit Price: $%{customdata[1]:,.2f}/kg<br>"
                    "Flagged Records: %{customdata[2]:,.0f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=70, t=10, b=10),
            xaxis_title="Illustrative Freight Saving (USD)",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_table:
        st.markdown("**Procurement Action Queue (Top 25 Routes)**")
        display_df = route_summary.head(25).copy()
        display_df["recommended_action"] = np.where(
            display_df["avg_price_kg"] <= 5.0,
            "High Priority: Shift Bulk to Ocean",
            "Review: Evaluate Ocean / Sea-Air Hybrid",
        )
        st.dataframe(
            display_df[
                ["trade_route", "flagged_records", "addressable_usd", "avg_price_kg", "est_savings_usd", "recommended_action"]
            ],
            use_container_width=True,
            hide_index=True,
            height=380,
            column_config={
                "trade_route": st.column_config.TextColumn("Trade Route"),
                "flagged_records": st.column_config.NumberColumn("Records", format="%d"),
                "addressable_usd": st.column_config.NumberColumn("Air Trade ($)", format="$%,.0f"),
                "avg_price_kg": st.column_config.NumberColumn("Avg $/kg", format="$%.2f"),
                "est_savings_usd": st.column_config.NumberColumn("Est. Saving ($)", format="$%,.0f"),
                "recommended_action": st.column_config.TextColumn("Recommended Action"),
            },
        )


def _render_valuation_audit_engine() -> None:
    df = load_ml_parquet("reg_test_results.parquet").copy()
    for col in ["reporter_name", "partner_name", "commodity", "im_exp"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    df["log_error"] = df["actual_value"] - df["predicted_value"]
    df["abs_log_error"] = df["log_error"].abs()
    df["actual_usd"] = np.expm1(df["actual_value"].clip(lower=0.0))
    df["pred_usd"] = np.expm1(df["predicted_value"].clip(lower=0.0))
    df["dollar_gap"] = (df["actual_usd"] - df["pred_usd"]).abs()
    df["value_ratio"] = np.where(df["pred_usd"] > 0, df["actual_usd"] / df["pred_usd"], np.nan)
    df["freight_mode"] = np.select(
        [df["is_air_freight"] == 1, df["is_land_freight"] == 1, df["is_special_freight"] == 1],
        ["Air", "Land", "Special"],
        default="Ocean",
    )

    st.subheader("Customs Valuation Anomaly & Audit Queue (XGBoost Residuals)")
    st.caption(
        "Flags holdout shipments where declared customs value deviates sharply from XGBoost's "
        "route-and-weight benchmark—surfacing potential misinvoicing or customs entry errors."
    )

    c1, c2, c3 = st.columns(3)
    log_thresh = c1.slider(
        "Log-Residual Alert Threshold",
        min_value=0.75,
        max_value=3.00,
        value=1.50,
        step=0.25,
        help="1.50 log units corresponds to roughly a 4.5x gap between declared and predicted value.",
        key="audit_log_thresh",
    )
    direction = c2.selectbox(
        "Anomaly Direction",
        ["All Anomalies", "Potential Under-Valuation (Actual < Pred)", "Potential Over-Valuation (Actual > Pred)"],
        key="audit_dir",
    )
    recovery_pct = c3.slider(
        "Assumed Audit / Error Recovery Rate (%)",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=1.0,
        help="Illustrative compliance assumption applied to total dollar valuation discrepancy.",
        key="audit_recovery_pct",
    )

    flagged = df[df["abs_log_error"] >= log_thresh].copy()
    if direction.startswith("Potential Under"):
        flagged = flagged[flagged["log_error"] < 0]
    elif direction.startswith("Potential Over"):
        flagged = flagged[flagged["log_error"] > 0]

    if flagged.empty:
        st.info("No holdout shipments exceed this residual threshold. Lower the threshold to inspect more records.")
        return

    total_gap = float(flagged["dollar_gap"].sum())
    est_impact = total_gap * (recovery_pct / 100.0)
    flag_rate = len(flagged) / len(df) * 100.0
    comm_counts = flagged["commodity"].value_counts()
    short_comm = _short(str(comm_counts.index[0]))
    top_comm_share = (comm_counts.iloc[0] / len(flagged)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Flagged Shipments", f"{len(flagged):,}", f"{flag_rate:.2f}% of holdout set", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Total Valuation Gap", _fmt_usd(total_gap), f"Residual >= {log_thresh:.2f} log", delta_color="off")
    with k3:
        with st.container(border=True):
            st.metric("Illustrative Compliance Value", _fmt_usd(est_impact), f"At {recovery_pct:.0f}% recovery rate")
    with k4:
        with st.container(border=True):
            st.metric("Top Flagged Share", f"{top_comm_share:.1f}%", short_comm, delta_color="off")

    st.divider()
    col_chart, col_table = st.columns([0.95, 1.35], gap="large")

    with col_chart:
        st.markdown("**Valuation Discrepancy by Commodity**")
        comm_agg = (
            flagged.groupby("commodity", as_index=False)
            .agg(dollar_gap=("dollar_gap", "sum"), count=("dollar_gap", "count"))
            .sort_values("dollar_gap", ascending=True)
        )
        comm_agg["short_name"] = comm_agg["commodity"].apply(lambda s: _short(s, 24))
        fig = go.Figure(
            go.Bar(
                x=comm_agg["dollar_gap"],
                y=comm_agg["short_name"],
                orientation="h",
                marker_color="#2563EB",
                text=[_fmt_usd(v) for v in comm_agg["dollar_gap"]],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([comm_agg["commodity"], comm_agg["count"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Total Valuation Gap: $%{x:,.0f}<br>"
                    "Flagged Shipments: %{customdata[1]:,.0f}<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=70, t=10, b=10),
            xaxis_title="Absolute Valuation Gap (USD)",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_table:
        st.markdown("**Top 30 Priority Audit Shipments (Sorted by Dollar Gap)**")
        queue = flagged.sort_values("dollar_gap", ascending=False).head(30).copy()
        queue["route"] = queue["reporter_name"] + " ↔ " + queue["partner_name"]
        queue["action"] = np.where(
            queue["log_error"] < 0,
            "Audit: Under-Declared vs Benchmark",
            "Verify: Over-Declared / Unit Error",
        )
        st.dataframe(
            queue[["route", "commodity", "freight_mode", "actual_usd", "pred_usd", "value_ratio", "action"]],
            use_container_width=True,
            hide_index=True,
            height=380,
            column_config={
                "route": st.column_config.TextColumn("Corridor"),
                "commodity": st.column_config.TextColumn("Commodity"),
                "freight_mode": st.column_config.TextColumn("Mode"),
                "actual_usd": st.column_config.NumberColumn("Declared ($)", format="$%,.0f"),
                "pred_usd": st.column_config.NumberColumn("Expected ($)", format="$%,.0f"),
                "value_ratio": st.column_config.NumberColumn("Actual / Exp", format="%.2fx"),
                "action": st.column_config.TextColumn("Prescribed Action"),
            },
        )


def _render_corridor_hedging_engine() -> None:
    df = load_ml_parquet("ts_test_results.parquet").copy()
    df["trade_corridor"] = df["trade_corridor"].astype(str)
    df["flowCode"] = df["flowCode"].astype(str)

    latest = df.sort_values("trade_date").groupby("trade_corridor", as_index=False).last()
    latest["pred_usd"] = latest["predicted_value"].clip(lower=0.0)

    st.subheader("Corridor Capacity & Volatility Playbook (Ridge Time Series)")
    st.caption(
        "Combines latest Ridge forecast momentum (vs. 3-month trailing average) with trailing "
        "volatility (Coefficient of Variation) to recommend contract vs. spot sourcing postures."
    )

    c1, c2, c3 = st.columns(3)
    min_corr_m = c1.slider(
        "Min Corridor 3-Mo Avg ($M)",
        min_value=1.0,
        max_value=100.0,
        value=10.0,
        step=5.0,
        help="Focuses executive decisions on material trade corridors.",
        key="hedge_min_m",
    )
    mom_thresh = c2.slider(
        "Momentum Alert Threshold (±%)", min_value=5, max_value=50, value=15, step=5, key="hedge_mom_thresh"
    )
    cv_thresh = c3.slider(
        "High-Volatility Threshold (CV = Std / Avg)",
        min_value=0.15,
        max_value=1.00,
        value=0.40,
        step=0.05,
        key="hedge_cv_thresh",
    )

    active = latest[latest["predictive_3mo_lag_avg"] >= min_corr_m * 1e6].copy()
    if active.empty:
        st.info("No corridors meet the minimum 3-month average size. Lower the corridor size slider.")
        return

    active["momentum_pct"] = (
        (active["pred_usd"] - active["predictive_3mo_lag_avg"]) / active["predictive_3mo_lag_avg"]
    ) * 100.0
    active["volatility_cv"] = active["rolling_3mo_std"] / active["predictive_3mo_lag_avg"]

    active["action"] = np.select(
        [
            (active["momentum_pct"] >= mom_thresh) & (active["volatility_cv"] >= cv_thresh),
            active["momentum_pct"] >= mom_thresh,
            active["momentum_pct"] <= -mom_thresh,
            active["volatility_cv"] >= cv_thresh,
        ],
        [
            "Surge + Volatile: Expand & Hedge Rates",
            "Growth + Stable: Lock Forward Contracts",
            "Contraction Alert: Trim Buffer & Spot-Buy",
            "High Volatility: Dual-Source / Cap Exposure",
        ],
        default="Stable Baseline: Standard Replenishment",
    )

    surge_n = int((active["momentum_pct"] >= mom_thresh).sum())
    drop_n = int((active["momentum_pct"] <= -mom_thresh).sum())
    vol_cap = float(active.loc[active["volatility_cv"] >= cv_thresh, "pred_usd"].sum())

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Material Corridors", f"{len(active):,}", f"3-mo avg >= ${min_corr_m:.0f}M", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Surge Alerts", f"{surge_n:,}", f">= +{mom_thresh}% vs 3-mo avg")
    with k3:
        with st.container(border=True):
            st.metric("Contraction Alerts", f"{drop_n:,}", f"<= -{mom_thresh}% vs 3-mo avg")
    with k4:
        with st.container(border=True):
            st.metric("High-Volatility Forecast", _fmt_usd(vol_cap), f"CV >= {cv_thresh:.2f}", delta_color="off")

    st.divider()
    col_chart, col_table = st.columns([1.05, 1.25], gap="large")

    with col_chart:
        st.markdown("**Corridor Risk Map: Forecast Momentum vs. Volatility**")
        fig = px.scatter(
            active,
            x="momentum_pct",
            y="volatility_cv",
            size="pred_usd",
            size_max=28,
            color="action",
            color_discrete_map=ACTION_COLORS,
            hover_name="trade_corridor",
            custom_data=["pred_usd", "predictive_3mo_lag_avg", "action"],
        )
        fig.update_traces(
            hovertemplate=(
                "<b>%{hovertext}</b><br>"
                "Forecast Momentum: %{x:+.1f}%<br>"
                "Volatility (CV): %{y:.2f}<br>"
                "Next-Mo Forecast: $%{customdata[0]:,.0f}<br>"
                "3-Mo Trailing Avg: $%{customdata[1]:,.0f}<br>"
                "Posture: %{customdata[2]}<extra></extra>"
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=400,
            margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="Forecast Momentum vs. 3-Mo Avg (%)",
            yaxis_title="3-Month Volatility (Std / Avg)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title="", font=dict(size=10)),
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_table:
        st.markdown("**Actionable Corridor Playbook (Sorted by Forecast Volume)**")
        play_df = active.sort_values("pred_usd", ascending=False).copy()
        st.dataframe(
            play_df[["trade_corridor", "pred_usd", "momentum_pct", "volatility_cv", "action"]],
            use_container_width=True,
            hide_index=True,
            height=400,
            column_config={
                "trade_corridor": st.column_config.TextColumn("Corridor"),
                "pred_usd": st.column_config.NumberColumn("Forecast ($)", format="$%,.0f"),
                "momentum_pct": st.column_config.NumberColumn("Momentum", format="%+.1f%%"),
                "volatility_cv": st.column_config.NumberColumn("Volatility (CV)", format="%.2f"),
                "action": st.column_config.TextColumn("Recommended Posture"),
            },
        )


def render_decisions_tab() -> None:
    playbook = st.radio(
        "Select Prescriptive Playbook",
        [
            "1. Air-to-Ocean Modal Shift (GMM)",
            "2. Customs Valuation Audit (XGBoost)",
            "3. Corridor Hedging Playbook (Ridge TS)",
        ],
        horizontal=True,
        key="decision_playbook_choice",
        label_visibility="collapsed",
    )
    st.divider()

    if playbook.startswith("1."):
        _render_modal_shift_engine()
    elif playbook.startswith("2."):
        _render_valuation_audit_engine()
    else:
        _render_corridor_hedging_engine()