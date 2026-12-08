import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_ml_artifact, load_ml_parquet

CLUSTER_NAMES = {
    0: "Core Bulk Surface",
    1: "Standard Air Cargo",
    2: "Micro Multi-Commodity",
    3: "Premium High-Density",
}

CLUSTER_COLORS = {
    0: "#2563EB",
    1: "#F59E0B",
    2: "#64748B",
    3: "#10B981",
}

TS_FEATURE_LABELS = {
    "lag_1_value": "Lag 1 Month ($)",
    "lag_12_value": "Lag 12 Months ($)",
    "predictive_3mo_lag_avg": "3-Mo Trailing Avg",
    "predictive_6mo_lag_avg": "6-Mo Trailing Avg",
    "rolling_3mo_std": "3-Mo Rolling Std",
    "rolling_6mo_std": "6-Mo Rolling Std",
    "trade_corridor": "Corridor (Target Enc)",
    "flowCode": "Flow Type (Target Enc)",
    "sin_month": "Seasonality (Sin)",
    "cos_month": "Seasonality (Cos)",
}

GMM_FEATURE_LABELS = {
    "trade_value": "Trade Value (log1p)",
    "price_per_kg": "Unit Price ($/kg)",
    "active_trading_months": "Active Months",
    "unique_commodities": "Unique Commodities",
    "air_freight_pct": "Air Freight Share",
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


def _short(text: str, limit: int = 24) -> str:
    return text if len(text) <= limit else text[: limit - 2] + "…"


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {
        "r2": r2,
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "medae": float(np.median(np.abs(err))),
    }


def _render_xgb_audit() -> None:
    df = load_ml_parquet("reg_test_results.parquet").copy()
    for col in ["reporter_name", "partner_name", "commodity", "im_exp"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    y_true = df["actual_value"].to_numpy(dtype=float)
    y_pred = df["predicted_value"].to_numpy(dtype=float)
    m = _regression_metrics(y_true, y_pred)
    df["abs_err"] = np.abs(y_true - y_pred)

    st.subheader("Valuation Model Audit (XGBoost Regression — 20% Holdout)")
    st.caption(
        f"Evaluated strictly out-of-sample across {len(df):,} unseen shipments on log1p(USD) scale. "
        "Non-linear tree interactions cut MAE from 1.73 (linear baseline) down to 0.34."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Holdout R²", f"{m['r2']:.4f}", f"{len(df):,} test rows", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Test MAE (log1p)", f"{m['mae']:.3f}", "vs 1.73 linear baseline")
    with k3:
        with st.container(border=True):
            st.metric("Test RMSE (log1p)", f"{m['rmse']:.3f}", "Penalizes large outliers", delta_color="off")
    with k4:
        with st.container(border=True):
            st.metric("Median Abs Error", f"{m['medae']:.3f}", f"~{np.exp(m['medae']):.2f}x typical factor", delta_color="off")

    st.divider()
    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        st.markdown("**Actual vs. Predicted Value (5,000-Row Sample, log1p)**")
        sample = df.sample(n=min(5_000, len(df)), random_state=42)
        min_v = float(min(sample["actual_value"].min(), sample["predicted_value"].min()))
        max_v = float(max(sample["actual_value"].max(), sample["predicted_value"].max()))

        fig = go.Figure()
        fig.add_trace(
            go.Scattergl(
                x=sample["actual_value"],
                y=sample["predicted_value"],
                mode="markers",
                name="Holdout Shipments",
                marker=dict(color="#2563EB", size=4, opacity=0.45),
                customdata=np.stack([sample["commodity"], sample["reporter_name"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    "Actual (log1p): %{x:.2f}<br>"
                    "Predicted (log1p): %{y:.2f}<extra></extra>"
                ),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Perfect Calibration (y = x)",
                line=dict(color="#F59E0B", width=2, dash="dash"),
                hoverinfo="skip",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Actual Customs Value (log1p USD)",
            yaxis_title="Predicted Value (log1p USD)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_right:
        st.markdown("**Holdout Error Breakdown by Commodity (MAE, log1p)**")
        comm_err = (
            df.groupby("commodity", as_index=False)
            .agg(mae=("abs_err", "mean"), count=("abs_err", "count"))
            .sort_values("mae", ascending=True)
        )
        comm_err["short_name"] = comm_err["commodity"].apply(lambda s: _short(s, 24))

        fig2 = go.Figure(
            go.Bar(
                x=comm_err["mae"],
                y=comm_err["short_name"],
                orientation="h",
                marker_color="#2563EB",
                text=[f"{v:.3f}" for v in comm_err["mae"]],
                textposition="outside",
                cliponaxis=False,
                customdata=np.stack([comm_err["commodity"], comm_err["count"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Holdout MAE (log1p): %{x:.4f}<br>"
                    "Holdout Rows: %{customdata[1]:,.0f}<extra></extra>"
                ),
            )
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=55, t=20, b=10),
            xaxis_title="Mean Absolute Error (log1p scale)",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig2)
        st.plotly_chart(fig2, use_container_width=True, theme=None)


def _render_ts_audit() -> None:
    df = load_ml_parquet("ts_test_results.parquet").copy()
    artifact = load_ml_artifact("ts_ridge.joblib.gz")
    df["trade_corridor"] = df["trade_corridor"].astype(str)

    y_true = df["actual_value"].to_numpy(dtype=float)
    y_pred = df["predicted_value"].to_numpy(dtype=float)
    m = _regression_metrics(y_true, y_pred)

    st.subheader("Forecast Model Audit (Ridge Time Series — 2023 Chronological Holdout)")
    st.caption(
        f"Trained on the first 80% of months and tested strictly on unseen 2023 corridors ({len(df):,} corridor-months). "
        "Leaky BI feature `reporting_3mo_avg` was excluded prior to training."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Holdout Test MAE", _fmt_usd(m["mae"]), f"{len(df):,} corridor-months", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Holdout Test RMSE", _fmt_usd(m["rmse"]), "Driven by heavy-tail lanes", delta_color="off")
    with k3:
        with st.container(border=True):
            st.metric("Median Abs Error", _fmt_usd(m["medae"]), "Typical corridor accuracy", delta_color="off")
    with k4:
        with st.container(border=True):
            st.metric("Holdout R²", f"{m['r2']:.4f}", "Ridge alpha = 0.1", delta_color="off")

    st.divider()
    col_left, col_right = st.columns([1.15, 1.05], gap="large")

    with col_left:
        st.markdown("**Aggregate 2023 Monthly Trade: Actual vs. Holdout Forecast**")
        monthly = (
            df.groupby("trade_date", as_index=False)
            .agg(actual=("actual_value", "sum"), predicted=("predicted_value", "sum"))
            .sort_values("trade_date")
        )
        monthly["predicted_clipped"] = monthly["predicted"].clip(lower=0.0)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=monthly["trade_date"],
                y=monthly["actual"] / 1e9,
                mode="lines+markers",
                name="2023 Actual ($B)",
                line=dict(color="#2563EB", width=2.8),
                hovertemplate="Actual (%{x|%b %Y}): $%{y:,.2f}B<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=monthly["trade_date"],
                y=monthly["predicted_clipped"] / 1e9,
                mode="lines+markers",
                name="Ridge Forecast ($B)",
                line=dict(color="#F59E0B", width=2.4, dash="dash"),
                hovertemplate="Forecast (%{x|%b %Y}): $%{y:,.2f}B<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=10, t=25, b=10),
            xaxis_title="",
            yaxis_title="Aggregate Monthly Trade ($ Billions)",
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=""),
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_right:
        st.markdown("**Standardized Ridge Model Coefficients (Signal Weight)**")
        pipe = artifact["model"]
        raw_names = pipe.named_steps["prep"].get_feature_names_out()
        coefs = pipe.named_steps["model"].coef_

        clean_names = [
            TS_FEATURE_LABELS.get(name.split("__", 1)[-1], name.split("__", 1)[-1])
            for name in raw_names
        ]
        coef_df = (
            pd.DataFrame({"feature": clean_names, "coef": coefs})
            .assign(abs_coef=lambda d: d["coef"].abs())
            .sort_values("abs_coef", ascending=True)
        )
        colors = ["#2563EB" if c >= 0 else "#EF4444" for c in coef_df["coef"]]

        fig2 = go.Figure(
            go.Bar(
                x=coef_df["coef"],
                y=coef_df["feature"],
                orientation="h",
                marker_color=colors,
                hovertemplate="<b>%{y}</b><br>Ridge Coefficient: %{x:,.0f}<extra></extra>",
            )
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=380,
            margin=dict(l=10, r=20, t=25, b=10),
            xaxis_title="Linear Weight (USD Impact per Scaled Unit)",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig2)
        st.plotly_chart(fig2, use_container_width=True, theme=None)


def _render_gmm_audit() -> None:
    df = load_ml_parquet("clust_results.parquet").copy()
    artifact = load_ml_artifact("clust_gmm.joblib.gz")
    feature_cols = artifact["feature_cols"]
    silhouette = float(artifact.get("silhouette_score", 0.56))

    st.subheader("Segmentation Audit (Gaussian Mixture Model, k=4)")
    st.caption(
        f"Segmented {len(df):,} route-level trade records across {df['trade_route'].nunique():,} unique routes "
        "using diagonal covariance GMM after StandardScaler normalization."
    )

    avg_conf = float(df["cluster_confidence"].mean()) * 100.0
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Silhouette Score", f"{silhouette:.2f}", "Outperformed K-Means", delta_color="off")
    with k2:
        with st.container(border=True):
            st.metric("Clusters (k)", f"{artifact.get('n_clusters', 4)}", "Diagonal covariance GMM", delta_color="off")
    with k3:
        with st.container(border=True):
            st.metric("Scored Records", f"{len(df):,}", f"{df['trade_route'].nunique():,} unique routes", delta_color="off")
    with k4:
        with st.container(border=True):
            st.metric("Avg Confidence", f"{avg_conf:.1f}%", "Sharp binary boundaries", delta_color="off")

    st.divider()
    col_left, col_right = st.columns([0.95, 1.25], gap="large")

    with col_left:
        st.markdown("**Record Distribution by Cluster**")
        counts = df["cluster"].value_counts().sort_index().reset_index()
        counts.columns = ["cluster", "records"]
        counts["share_pct"] = counts["records"] / len(df) * 100.0
        counts["label"] = counts["cluster"].map(lambda c: f"C{c}: {CLUSTER_NAMES[c]}")
        counts["color"] = counts["cluster"].map(CLUSTER_COLORS)
        counts = counts.iloc[::-1]

        fig = go.Figure(
            go.Bar(
                x=counts["records"],
                y=counts["label"],
                orientation="h",
                marker_color=counts["color"],
                text=[f"{r:,} ({s:.1f}%)" for r, s in zip(counts["records"], counts["share_pct"])],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>Records: %{x:,}<extra></extra>",
            )
        )
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=10, r=95, t=15, b=10),
            xaxis_title="Number of Trade Records",
            yaxis_title="",
            showlegend=False,
        )
        _strip_gridlines(fig)
        st.plotly_chart(fig, use_container_width=True, theme=None)

    with col_right:
        st.markdown("**Standardized Cluster Centroids (Z-Score Heatmap)**")
        gmm = artifact["model"].named_steps["model"]
        means = gmm.means_
        x_labels = [GMM_FEATURE_LABELS.get(c, c) for c in feature_cols]
        y_labels = [f"C{i}: {CLUSTER_NAMES[i]}" for i in range(means.shape[0])]

        fig2 = go.Figure(
            data=go.Heatmap(
                z=means,
                x=x_labels,
                y=y_labels,
                text=[[f"{v:+.2f}" for v in row] for row in means],
                texttemplate="%{text}",
                textfont=dict(size=11),
                xgap=3,
                ygap=3,
                colorscale="RdBu",
                zmid=0.0,
                colorbar=dict(title="Z-Score", thickness=12),
                hovertemplate="<b>%{y}</b><br>%{x}: %{z:+.2f} SD<extra></extra>",
            )
        )
        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=10, r=10, t=15, b=10),
            xaxis_title="",
            yaxis_title="",
        )
        _strip_gridlines(fig2)
        st.plotly_chart(fig2, use_container_width=True, theme=None)

    st.markdown("**Cluster Feature Profiles (Observed Means)**")
    profile = (
        df.groupby("cluster", as_index=False)
        .agg(
            records=("trade_value", "count"),
            avg_log_value=("trade_value", "mean"),
            avg_price_kg=("price_per_kg", "mean"),
            avg_air_pct=("air_freight_pct", "mean"),
            avg_months=("active_trading_months", "mean"),
            avg_comms=("unique_commodities", "mean"),
        )
        .sort_values("cluster")
    )
    profile["segment"] = profile["cluster"].map(lambda c: f"C{c}: {CLUSTER_NAMES[c]}")
    profile["share_pct"] = profile["records"] / len(df) * 100.0
    profile["avg_air_pct"] = profile["avg_air_pct"] * 100.0

    st.dataframe(
        profile[
            ["segment", "records", "share_pct", "avg_log_value", "avg_price_kg", "avg_air_pct", "avg_months", "avg_comms"]
        ],
        use_container_width=True,
        hide_index=True,
        column_config={
            "segment": st.column_config.TextColumn("Segment"),
            "records": st.column_config.NumberColumn("Records", format="%,d"),
            "share_pct": st.column_config.NumberColumn("Share", format="%.2f%%"),
            "avg_log_value": st.column_config.NumberColumn("Avg Value (log1p)", format="%.2f"),
            "avg_price_kg": st.column_config.NumberColumn("Avg $/kg", format="$%,.2f"),
            "avg_air_pct": st.column_config.NumberColumn("Air Freight", format="%.1f%%"),
            "avg_months": st.column_config.NumberColumn("Avg Months", format="%.2f"),
            "avg_comms": st.column_config.NumberColumn("Avg Commodities", format="%.2f"),
        },
    )


def _render_architecture_and_caveats() -> None:
    st.subheader("Zero-Disk Analytics & ML Platform Architecture")
    st.caption(
        "Designed for low-overhead cloud execution by pairing columnar Parquet storage on Hugging Face "
        "with in-memory DuckDB queries and cached scikit-learn / XGBoost inference."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.markdown("**1. Ingestion & Storage**")
            st.caption(
                "UN Comtrade filings (~1.2M raw rows across 11 markets & 9 HS4 commodities, 2018–2023) "
                "stored as compressed Parquet in private Hugging Face S3 buckets."
            )
    with c2:
        with st.container(border=True):
            st.markdown("**2. Analytics Engineering**")
            st.caption(
                "dbt silver views and Kimball gold marts materialized to MotherDuck—producing dedicated "
                "BI snapshots and leak-free ML feature tables."
            )
    with c3:
        with st.container(border=True):
            st.markdown("**3. Champion ML Export**")
            st.caption(
                "Three pipelines (XGBoost, Ridge TS, GMM) trained on 80% splits and exported as "
                "gzipped `.joblib.gz` bundles alongside unseen holdout `.parquet` files."
            )
    with c4:
        with st.container(border=True):
            st.markdown("**4. Serving Layer**")
            st.caption(
                "Streamlit downloads artifacts once via `st.cache_resource` / `st.cache_data` and "
                "queries Parquet via local in-memory DuckDB with minimal disk footprint."
            )

    st.divider()
    st.markdown("**Champion Model Registry (`LESSONED/comtrade-models`)**")

    registry = pd.DataFrame(
        [
            {
                "Task": "Shipment Valuation",
                "Champion Model": "XGBoost Regressor (hist, native categoricals)",
                "Validation Split": "80/20 Random Holdout + 3-Fold CV",
                "Key Holdout Metric": "R² 0.9797 · MAE 0.34 (log1p; linear baseline 1.73)",
                "Artifacts": "reg_xgboost.joblib.gz · reg_test_results.parquet",
            },
            {
                "Task": "Corridor Forecasting",
                "Champion Model": "Ridge Regression (alpha=0.1, TargetEncoder)",
                "Validation Split": "80/20 Chronological Split (2023) + TimeSeriesSplit",
                "Key Holdout Metric": "MAE $5.96M · RMSE $36.97M",
                "Artifacts": "ts_ridge.joblib.gz · ts_test_results.parquet",
            },
            {
                "Task": "Trade Segmentation",
                "Champion Model": "Gaussian Mixture Model (k=4, diag covariance)",
                "Validation Split": "Unsupervised Silhouette Showdown vs K-Means",
                "Key Holdout Metric": "Silhouette 0.56 across 199,653 records",
                "Artifacts": "clust_gmm.joblib.gz · clust_results.parquet",
            },
        ]
    )
    st.dataframe(registry, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("**Engineering Transparency & Modeling Caveats**")

    with st.expander("1. Customs Unit Values vs. Carrier Freight Rates", expanded=True):
        st.write(
            "UN Comtrade reports customs valuation (blending FOB exports and CIF imports) divided by net weight in kg. "
            "XGBoost's freight-mode sensitivity reflects historical valuation patterns in customs filings rather than "
            "live ocean or air carrier freight quotes."
        )

    with st.expander("2. Time-Series Heavy-Tailed Error (MAE vs. RMSE Gap)", expanded=False):
        st.write(
            "The gap between Ridge Test MAE ($5.96M) and Test RMSE ($36.97M) is driven by extreme monthly swings "
            "in a small number of massive Petroleum and Gold corridors. In live forecasting, linear predictions below "
            "$0 on sparse corridors are clipped to $0 while raw predictions remain intact in this audit tab."
        )

    with st.expander("3. GMM Granularity & Cluster 2 Edge Case", expanded=False):
        st.write(
            "GMM clustered 199,653 route-level trade records spanning 1,575 unique routes rather than 72-month aggregated "
            "corridors. Because `unique_commodities == 2` appears on only 39 rows, diagonal GMM isolates those 39 rows "
            "into Cluster 2 and produces near-100% posterior confidence across binary/integer boundaries."
        )

    with st.expander("4. Decision Engine Scenario Assumptions", expanded=False):
        st.write(
            "Because Comtrade excludes internal freight invoices and customs audit recovery costs, financial impact "
            "sliders in Tab 3 (assumed Air-to-Ocean savings % and audit recovery %) are explicit planning assumptions "
            "designed for sensitivity testing rather than guaranteed P&L projections."
        )


def render_audit_tab() -> None:
    audit_choice = st.radio(
        "Select Audit View",
        [
            "1. Valuation Audit (XGBoost)",
            "2. Forecast Audit (Ridge TS)",
            "3. Segmentation Audit (GMM)",
            "4. Architecture & Caveats",
        ],
        horizontal=True,
        key="audit_view_choice",
        label_visibility="collapsed",
    )
    st.divider()

    if audit_choice.startswith("1."):
        _render_xgb_audit()
    elif audit_choice.startswith("2."):
        _render_ts_audit()
    elif audit_choice.startswith("3."):
        _render_gmm_audit()
    else:
        _render_architecture_and_caveats()