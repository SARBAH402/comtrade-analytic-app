import calendar
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_ml_artifact, load_ml_parquet

CLUSTER_META = {
    0: {
        "name": "Core Bulk Surface",
        "share": "75.4%",
        "color": "#2563EB",
        "summary": (
            "Non-air bulk shipments (Ocean, Land, or Pipeline) carrying higher total "
            "capital value at low unit pricing (~$1.26/kg average)."
        ),
    },
    1: {
        "name": "Standard Air Cargo",
        "share": "20.5%",
        "color": "#F59E0B",
        "summary": (
            "100% air-routed trade records with moderate shipment value and slightly "
            "higher unit density (~$2.78/kg average)."
        ),
    },
    2: {
        "name": "Micro Multi-Commodity",
        "share": "0.02%",
        "color": "#64748B",
        "summary": (
            "Rare edge-case records (39 of 199K rows) combining very small dollar value "
            "with multiple commodities and repeated months."
        ),
    },
    3: {
        "name": "Premium High-Density",
        "share": "4.1%",
        "color": "#10B981",
        "summary": (
            "Ultra-high value-to-weight records (~$372/kg average, up to $7,278/kg), "
            "typically driven by precious metals and specialized high-density cargo."
        ),
    },
}

GMM_FEATURE_LABELS = {
    "trade_value": "Trade Value (log1p)",
    "price_per_kg": "Unit Price ($/kg)",
    "air_freight_pct": "Air Freight Share",
    "active_trading_months": "Active Months",
    "unique_commodities": "Unique Commodities",
}

FREIGHT_FLAGS = {
    "Ocean (Baseline)": (0, 0, 0),
    "Air": (0, 0, 1),
    "Land": (1, 0, 0),
    "Special / Pipeline": (0, 1, 0),
}


def _strip_gridlines(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    return fig


def _fmt_usd(value: float, show_sign: bool = False) -> str:
    sign = "+" if show_sign and value > 0 else ("-" if value < 0 else "")
    v = abs(value)
    if v >= 1e9:
        return f"{sign}${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.2f}M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:.1f}K"
    return f"{sign}${v:,.0f}"


def _build_xgb_row(
    artifact: dict,
    trade_month: int,
    reporter: str,
    partner: str,
    commodity: str,
    flow: str,
    freight_mode: str,
    weight_kg: float,
    qty: float,
) -> pd.DataFrame:
    is_land, is_special, is_air = FREIGHT_FLAGS[freight_mode]
    record = {
        "trade_month": int(trade_month),
        "reporter_name": reporter,
        "partner_name": partner,
        "commodity": commodity,
        "im_exp": flow,
        "is_land_freight": int(is_land),
        "is_special_freight": int(is_special),
        "is_air_freight": int(is_air),
        "wght_kg": float(np.log1p(max(weight_kg, 0.0))),
        "qty": float(np.log1p(max(qty, 0.0))),
    }
    row = pd.DataFrame([record])[artifact["feature_cols"]]
    for col, cats in artifact["cat_categories"].items():
        if col in row.columns:
            row[col] = pd.Categorical(row[col], categories=cats)
    return row


def _render_xgb_predictor() -> None:
    artifact = load_ml_artifact("reg_xgboost.joblib.gz")
    model = artifact["model"]
    cats = artifact["cat_categories"]

    st.subheader("Shipment Valuation Simulator (XGBoost Regression)")
    st.caption(
        "Estimates expected customs value (USD) from route, commodity, weight, and freight mode. "
        "Inputs are log1p-transformed to match the trained feature space and inverted back to dollars."
    )

    col_in, col_out = st.columns([1.05, 1.25], gap="large")

    with col_in:
        with st.container(border=True):
            reporters = list(cats["reporter_name"])
            partners = list(cats["partner_name"])
            commodities = list(cats["commodity"])
            flows = list(cats["im_exp"])

            c1, c2 = st.columns(2)
            reporter = c1.selectbox(
                "Reporting Market",
                reporters,
                index=reporters.index("Ghana") if "Ghana" in reporters else 0,
                key="xgb_reporter",
            )
            partner = c2.selectbox(
                "Trade Partner",
                partners,
                index=partners.index("China") if "China" in partners else 0,
                key="xgb_partner",
            )

            commodity = st.selectbox("Commodity", commodities, index=0, key="xgb_commodity")

            c3, c4 = st.columns(2)
            flow = c3.radio("Flow", flows, horizontal=True, key="xgb_flow")
            month_num = c4.selectbox(
                "Trade Month",
                list(range(1, 13)),
                format_func=lambda m: calendar.month_name[m],
                index=5,
                key="xgb_month",
            )

            freight_mode = st.selectbox("Freight Mode", list(FREIGHT_FLAGS.keys()), index=0, key="xgb_freight")

            weight_kg = st.number_input(
                "Net Weight (kg)",
                min_value=1.0,
                max_value=1_000_000_000.0,
                value=50_000.0,
                step=1_000.0,
                format="%.0f",
                key="xgb_weight",
            )

            custom_qty = st.checkbox(
                "Specify separate Quantity (defaults to Net Weight)", value=False, key="xgb_custom_qty"
            )
            qty = (
                st.number_input(
                    "Quantity (model units)",
                    min_value=1.0,
                    max_value=1_000_000_000.0,
                    value=weight_kg,
                    step=1_000.0,
                    format="%.0f",
                    key="xgb_qty",
                )
                if custom_qty
                else weight_kg
            )

    x_selected = _build_xgb_row(
        artifact, month_num, reporter, partner, commodity, flow, freight_mode, weight_kg, qty
    )
    pred_log = float(model.predict(x_selected)[0])
    pred_usd = float(np.expm1(max(pred_log, 0.0)))
    implied_price = pred_usd / weight_kg if weight_kg > 0 else 0.0

    mode_rows = []
    for m_name in FREIGHT_FLAGS:
        x_m = _build_xgb_row(artifact, month_num, reporter, partner, commodity, flow, m_name, weight_kg, qty)
        m_usd = float(np.expm1(max(float(model.predict(x_m)[0]), 0.0)))
        mode_rows.append({"mode": m_name, "predicted_usd": m_usd})
    mode_df = pd.DataFrame(mode_rows).sort_values("predicted_usd", ascending=True)

    with col_out:
        m1, m2, m3 = st.columns(3)
        with m1:
            with st.container(border=True):
                st.metric("Predicted Value (USD)", _fmt_usd(pred_usd))
        with m2:
            with st.container(border=True):
                st.metric("Implied Unit Price ($/kg)", f"${implied_price:,.2f}")
        with m3:
            with st.container(border=True):
                st.metric("Model Scale (log1p)", f"{pred_log:.2f}")

        st.markdown("**Freight Mode Sensitivity (Same Shipment Profile)**")
        colors = ["#F59E0B" if m == freight_mode else "#2563EB" for m in mode_df["mode"]]
        fig = go.Figure(
            go.Bar(
                x=mode_df["predicted_usd"],
                y=mode_df["mode"],
                orientation="h",
                marker_color=colors,
                text=[_fmt_usd(v) for v in mode_df["predicted_usd"]],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Predicted Value: $%{x:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=290,
            margin=dict(l=10, r=70, t=10, b=10),
            xaxis_title="Predicted Shipment Value (USD)",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

        st.caption(
            "Note: Highlighted bar shows your selected freight mode. Sensitivity reflects "
            "historical valuation patterns in Comtrade filings rather than a freight rate quote."
        )


def _render_ts_forecaster() -> None:
    artifact = load_ml_artifact("ts_ridge.joblib.gz")
    ts_df = load_ml_parquet("ts_test_results.parquet")
    model = artifact["model"]

    st.subheader("Corridor Monthly Trade Forecaster (Ridge Time Series)")
    st.caption(
        "Forecasts next-month corridor value (USD) using strictly lagged momentum, volatility, "
        "and cyclical month encodings. Trailing features auto-fill from the corridor's 2023 history."
    )

    corridor_totals = (
        ts_df.groupby("trade_corridor", as_index=False)["actual_value"]
        .sum()
        .sort_values("actual_value", ascending=False)
    )
    corridors = corridor_totals["trade_corridor"].tolist()

    col_in, col_out = st.columns([1.0, 1.35], gap="large")

    with col_in:
        with st.container(border=True):
            selected_corridor = st.selectbox(
                "Trade Corridor (Sorted by 2023 Volume)", corridors, index=0, key="ts_corridor"
            )

            hist = ts_df[ts_df["trade_corridor"] == selected_corridor].sort_values("trade_date")
            last_row = hist.iloc[-1]
            flow_code = str(last_row["flowCode"])
            flow_label = "Export (X)" if flow_code == "X" else "Import (M)"
            last_date = pd.to_datetime(last_row["trade_date"])
            default_next_month = (last_date.month % 12) + 1

            st.caption(f"Detected Flow: **{flow_label}**  •  Latest Actual: **{last_date:%b %Y}**")

            target_month = st.selectbox(
                "Target Forecast Month",
                list(range(1, 13)),
                index=default_next_month - 1,
                format_func=lambda m: calendar.month_name[m],
                key="ts_month",
            )

            shock_pct = st.slider(
                "What-If Shock on Most Recent Month (%)",
                min_value=-50,
                max_value=50,
                value=0,
                step=5,
                help="Adjusts the latest observed monthly trade value and recalculates trailing lag averages and volatility.",
                key="ts_shock",
            )

            vals = hist["actual_value"].to_numpy(dtype=float).copy()
            vals_shocked = vals.copy()
            vals_shocked[-1] = max(0.0, vals_shocked[-1] * (1.0 + shock_pct / 100.0))

            auto_lag_1 = float(vals_shocked[-1])
            auto_lag_12 = float(vals_shocked[-12]) if len(vals_shocked) >= 12 else float(last_row["lag_12_value"])
            auto_avg_3 = float(np.mean(vals_shocked[-3:])) if len(vals_shocked) >= 3 else float(last_row["predictive_3mo_lag_avg"])
            auto_avg_6 = float(np.mean(vals_shocked[-6:])) if len(vals_shocked) >= 6 else float(last_row["predictive_6mo_lag_avg"])
            auto_std_3 = float(np.std(vals_shocked[-3:], ddof=1)) if len(vals_shocked) >= 3 else float(last_row["rolling_3mo_std"])
            auto_std_6 = float(np.std(vals_shocked[-6:], ddof=1)) if len(vals_shocked) >= 6 else float(last_row["rolling_6mo_std"])

            with st.expander("Inspect / Override Lag Features ($ USD)", expanded=False):
                lag_1 = st.number_input("Lag 1 Month ($)", min_value=0.0, value=auto_lag_1, format="%.0f")
                lag_12 = st.number_input("Lag 12 Months ($)", min_value=0.0, value=auto_lag_12, format="%.0f")
                avg_3 = st.number_input("3-Mo Trailing Avg ($)", min_value=0.0, value=auto_avg_3, format="%.0f")
                avg_6 = st.number_input("6-Mo Trailing Avg ($)", min_value=0.0, value=auto_avg_6, format="%.0f")
                std_3 = st.number_input("3-Mo Rolling Std ($)", min_value=0.0, value=auto_std_3, format="%.0f")
                std_6 = st.number_input("6-Mo Rolling Std ($)", min_value=0.0, value=auto_std_6, format="%.0f")

    feature_row = pd.DataFrame(
        [
            {
                "trade_corridor": selected_corridor,
                "flowCode": flow_code,
                "lag_1_value": lag_1,
                "lag_12_value": lag_12,
                "predictive_3mo_lag_avg": avg_3,
                "predictive_6mo_lag_avg": avg_6,
                "rolling_3mo_std": std_3,
                "rolling_6mo_std": std_6,
                "sin_month": float(np.sin(2.0 * np.pi * target_month / 12.0)),
                "cos_month": float(np.cos(2.0 * np.pi * target_month / 12.0)),
            }
        ]
    )[artifact["feature_cols"]]

    raw_pred = float(model.predict(feature_row)[0])
    pred_clipped = max(0.0, raw_pred)
    if avg_3 > 0:
        delta_vs_avg3 = f"{((pred_clipped - avg_3) / avg_3) * 100:+.1f}% vs 3-mo avg"
        delta_color_m1 = "normal"
    else:
        delta_vs_avg3 = "No prior 3-mo flow"
        delta_color_m1 = "off"

    cv_ratio = (std_3 / avg_3) if avg_3 > 0 else 0.0

    with col_out:
        m1, m2, m3 = st.columns(3)
        with m1:
            with st.container(border=True):
                st.metric("Forecasted Value", _fmt_usd(pred_clipped), delta_vs_avg3, delta_color=delta_color_m1)
        with m2:
            with st.container(border=True):
                st.metric("3-Mo Trailing Avg", _fmt_usd(avg_3), "Trailing baseline", delta_color="off")
        with m3:
            with st.container(border=True):
                st.metric("3-Mo Volatility (Std)", _fmt_usd(std_3), f"CV: {cv_ratio:.2f}", delta_color="off")

        if raw_pred < 0:
            st.caption(
                f"Linear Ridge raw output was {_fmt_usd(raw_pred)}; clipped to $0 for non-negative trade valuation."
            )

        next_plot_date = last_date + pd.DateOffset(months=1)
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist["trade_date"],
                y=hist["actual_value"],
                mode="lines+markers",
                name="2023 Actual",
                line=dict(color="#2563EB", width=2.5),
                hovertemplate="Actual (%{x|%b %Y}): $%{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=hist["trade_date"],
                y=hist["predicted_value"].clip(lower=0),
                mode="lines",
                name="2023 Holdout Pred",
                line=dict(color="#64748B", width=1.8, dash="dot"),
                hovertemplate="Holdout Pred (%{x|%b %Y}): $%{y:,.0f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[next_plot_date],
                y=[pred_clipped],
                mode="markers",
                name=f"Live Forecast ({calendar.month_abbr[target_month]})",
                marker=dict(color="#F59E0B", size=12, symbol="diamond"),
                hovertemplate=f"<b>Live Forecast ({calendar.month_name[target_month]})</b><br>Value: $%{{y:,.0f}}<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="",
            yaxis_title="Monthly Corridor Value (USD)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, title=""),
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)


def _apply_gmm_preset(usd: float, price: float, air: float, months: int, comms: int) -> None:
    st.session_state["gmm_usd"] = float(usd)
    st.session_state["gmm_price"] = float(price)
    st.session_state["gmm_air"] = float(air)
    st.session_state["gmm_months"] = int(months)
    st.session_state["gmm_comms"] = int(comms)


def _render_gmm_segmenter() -> None:
    artifact = load_ml_artifact("clust_gmm.joblib.gz")
    model = artifact["model"]
    feature_cols = artifact["feature_cols"]

    st.subheader("Trade Profile Segmenter (Gaussian Mixture Model, k=4)")
    st.caption(
        "Assigns a trade record to one of four probabilistic segments and compares your inputs "
        "against the cluster centroid in standardized (Z-score) space."
    )

    defaults = {"gmm_usd": 150_000.0, "gmm_price": 2.50, "gmm_air": 0.0, "gmm_months": 1, "gmm_comms": 1}
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.caption("Quick Archetype Presets:")
    p1, p2, p3, p4 = st.columns(4)
    p1.button("Bulk Ocean Cargo", use_container_width=True, on_click=_apply_gmm_preset, args=(500_000.0, 1.25, 0.0, 1, 1))
    p2.button("Standard Air Freight", use_container_width=True, on_click=_apply_gmm_preset, args=(50_000.0, 3.00, 1.0, 1, 1))
    p3.button("High-Density Gold", use_container_width=True, on_click=_apply_gmm_preset, args=(250_000.0, 450.00, 0.35, 1, 1))
    p4.button("Multi-Commodity Niche", use_container_width=True, on_click=_apply_gmm_preset, args=(50.0, 2.40, 0.30, 2, 2))

    col_in, col_out = st.columns([1.0, 1.3], gap="large")

    with col_in:
        with st.container(border=True):
            usd_value = st.number_input(
                "Trade Value (USD)", min_value=1.0, max_value=10_000_000_000.0, step=10_000.0, format="%.0f", key="gmm_usd"
            )
            unit_price = st.number_input(
                "Unit Price ($/kg — Raw Scale)", min_value=0.05, max_value=7_500.0, step=1.0, format="%.2f", key="gmm_price"
            )
            air_pct = st.slider(
                "Air Freight Share",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                help="0.0 = Surface/Ocean only; 1.0 = 100% Air freight.",
                key="gmm_air",
            )
            c1, c2 = st.columns(2)
            active_months = c1.slider("Active Months", min_value=1, max_value=9, key="gmm_months")
            unique_comms = c2.radio("Unique Commodities", [1, 2], horizontal=True, key="gmm_comms")

    x_row = pd.DataFrame(
        [
            {
                "trade_value": float(np.log1p(usd_value)),
                "price_per_kg": float(unit_price),
                "active_trading_months": int(active_months),
                "unique_commodities": int(unique_comms),
                "air_freight_pct": float(air_pct),
            }
        ]
    )[feature_cols]

    pred_cluster = int(model.predict(x_row)[0])
    probs = model.predict_proba(x_row)[0]
    confidence = float(probs[pred_cluster]) * 100.0
    meta = CLUSTER_META[pred_cluster]

    scaler = model.named_steps["scaler"]
    gmm = model.named_steps["model"]
    input_z = scaler.transform(x_row)[0]
    centroid_z = gmm.means_[pred_cluster]

    display_order = [
        "trade_value",
        "price_per_kg",
        "air_freight_pct",
        "active_trading_months",
        "unique_commodities",
    ][::-1]
    idx_map = {col: i for i, col in enumerate(feature_cols)}

    labels = [GMM_FEATURE_LABELS[col] for col in display_order]
    user_z_vals = [float(input_z[idx_map[col]]) for col in display_order]
    cent_z_vals = [float(centroid_z[idx_map[col]]) for col in display_order]

    with col_out:
        m1, m2 = st.columns(2)
        with m1:
            with st.container(border=True):
                st.metric("Assigned Segment", f"Cluster {pred_cluster}", meta["name"], delta_color="off")
        with m2:
            with st.container(border=True):
                st.metric("Posterior Confidence", f"{confidence:.1f}%", f"{meta['share']} of records", delta_color="off")

        st.info(meta["summary"])

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                y=labels,
                x=cent_z_vals,
                name=f"Cluster {pred_cluster} Centroid",
                orientation="h",
                marker_color="#2563EB",
                hovertemplate="<b>%{y}</b><br>Cluster Centroid Z-Score: %{x:+.2f} SD<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                y=labels,
                x=user_z_vals,
                name="Your Input",
                orientation="h",
                marker_color="#F59E0B",
                hovertemplate="<b>%{y}</b><br>Your Input Z-Score: %{x:+.2f} SD<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            barmode="group",
            height=265,
            margin=dict(l=10, r=20, t=28, b=10),
            xaxis_title="Standard Deviations from Dataset Mean (Z-Score)",
            yaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

        st.caption(
            "Why confidence is ~100%: Binary/integer features (`Air Freight Share`, `Unique Commodities`) "
            "have near-zero variance within clusters, creating sharp Gaussian boundaries."
        )


def render_predictor_tab() -> None:
    model_choice = st.radio(
        "Select Live Model Sandbox",
        [
            "1. Shipment Valuation (XGBoost)",
            "2. Corridor Forecast (Ridge Time Series)",
            "3. Trade Segmenter (GMM Clustering)",
        ],
        horizontal=True,
        key="predictor_model_choice",
        label_visibility="collapsed",
    )
    st.divider()

    if model_choice.startswith("1."):
        _render_xgb_predictor()
    elif model_choice.startswith("2."):
        _render_ts_forecaster()
    else:
        _render_gmm_segmenter()