import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

MODE_ORDER = ["Ocean", "Air", "Land", "Inland Water", "Other"]
MODE_COLORS = {
    "Ocean": "#2563EB",
    "Air": "#F59E0B",
    "Land": "#64748B",
    "Inland Water": "#475569",
    "Other": "#334155",
}


def _strip_gridlines(fig: go.Figure) -> go.Figure:
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False)
    return fig


def _fmt_usd(value: float, show_sign: bool = False) -> str:
    sign = "+" if show_sign and value > 0 else ("-" if value < 0 else "")
    v = abs(value)
    if v >= 1e12:
        return f"{sign}${v / 1e12:.2f}T"
    if v >= 1e9:
        return f"{sign}${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.1f}M"
    return f"{sign}${v:,.0f}"


def _fmt_mt(weight_kg: float) -> str:
    mt = weight_kg / 1000.0
    if mt >= 1e9:
        return f"{mt / 1e9:.2f}B MT"
    if mt >= 1e6:
        return f"{mt / 1e6:.2f}M MT"
    if mt >= 1e3:
        return f"{mt / 1e3:.1f}K MT"
    return f"{mt:,.0f} MT"


def _compute_metrics(df: pd.DataFrame) -> dict:
    total_val = float(df["total_value_usd"].sum())
    total_kg = float(df["total_weight_kg"].sum())
    exports = float(df.loc[df["trade_flow"] == "Export", "total_value_usd"].sum())
    imports = float(df.loc[df["trade_flow"] == "Import", "total_value_usd"].sum())
    return {
        "capital": total_val,
        "net_balance": exports - imports,
        "volume_kg": total_kg,
        "unit_price": total_val / total_kg if total_kg > 0 else 0.0,
    }


def _pct_delta(curr: float, prev: float) -> str | None:
    if prev == 0:
        return None
    return f"{((curr - prev) / abs(prev)) * 100:+.1f}%"


def _render_kpis(df_filtered: pd.DataFrame, df_no_year: pd.DataFrame, selected_year: str) -> None:
    current = _compute_metrics(df_filtered)
    latest_y = (
        int(df_filtered["trade_year"].max())
        if selected_year == "All (2018–2023)"
        else int(selected_year)
    )
    prev_y = latest_y - 1

    df_curr_y = df_no_year[df_no_year["trade_year"] == latest_y]
    df_prev_y = df_no_year[df_no_year["trade_year"] == prev_y]

    if not df_prev_y.empty and not df_curr_y.empty:
        m_curr = _compute_metrics(df_curr_y)
        m_prev = _compute_metrics(df_prev_y)
        yoy_tag = f"{latest_y} vs {prev_y}"
        cap_delta = f"{_pct_delta(m_curr['capital'], m_prev['capital'])} ({yoy_tag})"
        bal_delta = f"{_fmt_usd(m_curr['net_balance'] - m_prev['net_balance'], show_sign=True)} ({yoy_tag})"
        vol_delta = f"{_pct_delta(m_curr['volume_kg'], m_prev['volume_kg'])} ({yoy_tag})"
        prc_delta = f"{_pct_delta(m_curr['unit_price'], m_prev['unit_price'])} ({yoy_tag})"
    else:
        cap_delta = bal_delta = vol_delta = prc_delta = None

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.metric("Capital Flow (USD)", _fmt_usd(current["capital"]), cap_delta)
    with c2:
        with st.container(border=True):
            st.metric(
                "Net Trade Balance",
                _fmt_usd(current["net_balance"], show_sign=True),
                bal_delta,
                help="Exports minus Imports within the active filter selection.",
            )
    with c3:
        with st.container(border=True):
            st.metric("Total Volume (Metric Tons)", _fmt_mt(current["volume_kg"]), vol_delta)
    with c4:
        with st.container(border=True):
            st.metric(
                "Weighted Unit Price ($/kg)",
                f"${current['unit_price']:,.2f}",
                prc_delta,
                help="Blended volume-weighted unit value: Sum(USD) / Sum(KG).",
            )

    st.caption(
        "Weighted Unit Price is blended across active commodities (Sum USD / Sum KG). "
        "Hover over any commodity or freight cell below for commodity-specific unit pricing."
    )


def _render_commodity_bar(df: pd.DataFrame) -> None:
    st.subheader("Capital Flow by Commodity")
    top_mode = st.radio(
        "Display", ["Top 5", "All 9"], horizontal=True, key="comm_top_n", label_visibility="collapsed"
    )

    agg = (
        df.groupby(["commodity", "commodity_sector"], as_index=False)
        .agg(total_value_usd=("total_value_usd", "sum"), total_weight_kg=("total_weight_kg", "sum"))
        .sort_values("total_value_usd", ascending=False)
    )
    total_all = agg["total_value_usd"].sum()
    if top_mode == "Top 5":
        agg = agg.head(5)

    agg = agg.sort_values("total_value_usd", ascending=True)
    agg["share_pct"] = (agg["total_value_usd"] / total_all * 100.0) if total_all > 0 else 0.0
    agg["volume_mt"] = agg["total_weight_kg"] / 1000.0
    agg["unit_price"] = np.where(
        agg["total_weight_kg"] > 0, agg["total_value_usd"] / agg["total_weight_kg"], 0.0
    )
    agg["label"] = agg["total_value_usd"].apply(_fmt_usd)

    fig = px.bar(
        agg,
        x="total_value_usd",
        y="commodity",
        orientation="h",
        text="label",
        custom_data=["commodity_sector", "share_pct", "volume_mt", "unit_price"],
    )
    fig.update_traces(
        marker_color="#2563EB",
        textposition="outside",
        cliponaxis=False,
        hovertemplate=(
            "<b>%{y}</b> (%{customdata[0]})<br>"
            "Capital Flow: $%{x:,.0f}<br>"
            "Share of Total Trade: %{customdata[1]:.1f}%<br>"
            "Volume: %{customdata[2]:,.0f} MT<br>"
            "Weighted Price: $%{customdata[3]:,.2f}/kg<extra></extra>"
        ),
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=10, r=65, t=10, b=10),
        xaxis_title="Capital Flow (USD)",
        yaxis_title="",
        showlegend=False,
    )
    _strip_gridlines(fig)
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _render_commodity_mode_heatmap(df: pd.DataFrame) -> None:
    st.subheader("Commodity × Freight Mode Matrix")
    metric_mode = st.radio(
        "Heatmap Metric",
        ["% Share by Mode", "Capital Flow (Log $)"],
        horizontal=True,
        key="heatmap_metric",
        label_visibility="collapsed",
    )

    piv_val = df.pivot_table(
        index="commodity", columns="shipment_mode", values="total_value_usd", aggfunc="sum", fill_value=0.0
    )
    piv_kg = df.pivot_table(
        index="commodity", columns="shipment_mode", values="total_weight_kg", aggfunc="sum", fill_value=0.0
    ).reindex(index=piv_val.index, columns=piv_val.columns, fill_value=0.0)

    row_order = piv_val.sum(axis=1).sort_values(ascending=True).index
    col_order = [m for m in MODE_ORDER if m in piv_val.columns] + [
        m for m in piv_val.columns if m not in MODE_ORDER
    ]
    piv_val = piv_val.loc[row_order, col_order]
    piv_kg = piv_kg.loc[row_order, col_order]

    row_totals = piv_val.sum(axis=1).replace(0, np.nan)
    piv_share = piv_val.div(row_totals, axis=0).fillna(0.0) * 100.0
    piv_price = np.where(piv_kg.values > 0, piv_val.values / piv_kg.values, 0.0)

    if metric_mode == "% Share by Mode":
        z_data = piv_share.values
        colorbar_title = "% Share"
        text_labels = [[f"{v:.0f}%" if v >= 1.0 else "" for v in row] for row in piv_share.values]
    else:
        z_data = np.where(piv_val.values > 0, np.log10(piv_val.values), np.nan)
        colorbar_title = "Log10($)"
        text_labels = [[_fmt_usd(v) if v > 0 else "" for v in row] for row in piv_val.values]

    customdata = np.dstack([piv_val.values / 1e9, piv_share.values, piv_kg.values / 1000.0, piv_price])

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=piv_val.columns.tolist(),
            y=piv_val.index.tolist(),
            text=text_labels,
            texttemplate="%{text}",
            textfont=dict(size=11),
            xgap=3,
            ygap=3,
            customdata=customdata,
            colorscale=[[0.0, "#161B22"], [0.35, "#1E3A8A"], [0.70, "#2563EB"], [1.0, "#60A5FA"]],
            colorbar=dict(title=colorbar_title, thickness=12),
            hovertemplate=(
                "<b>%{y} via %{x}</b><br>"
                "Capital Flow: $%{customdata[0]:,.2f}B<br>"
                "Share of Commodity: %{customdata[1]:.1f}%<br>"
                "Volume: %{customdata[2]:,.0f} MT<br>"
                "Weighted Price: $%{customdata[3]:,.2f}/kg<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="",
        yaxis_title="",
    )
    _strip_gridlines(fig)
    st.plotly_chart(fig, use_container_width=True, theme=None)


def _render_freight_trends(df: pd.DataFrame) -> None:
    st.subheader("Bulk (Ocean) vs. Premium (Air) Freight Trends (2018–2023)")
    view_mode = st.radio(
        "Metric",
        ["Capital Flow ($B)", "Modal Share (%)", "Unit Price ($/kg)"],
        horizontal=True,
        key="freight_metric",
        label_visibility="collapsed",
    )

    monthly = (
        df.groupby(["trade_date", "shipment_mode"], as_index=False)
        .agg(total_value_usd=("total_value_usd", "sum"), total_weight_kg=("total_weight_kg", "sum"))
        .sort_values("trade_date")
    )
    monthly["value_b"] = monthly["total_value_usd"] / 1e9
    month_totals = monthly.groupby("trade_date")["total_value_usd"].transform("sum")
    monthly["share_pct"] = np.where(month_totals > 0, monthly["total_value_usd"] / month_totals * 100.0, 0.0)
    monthly["unit_price"] = np.where(
        monthly["total_weight_kg"] > 0, monthly["total_value_usd"] / monthly["total_weight_kg"], np.nan
    )

    available_modes = monthly["shipment_mode"].dropna().unique().tolist()
    ordered_modes = [m for m in MODE_ORDER if m in available_modes] + [
        m for m in sorted(available_modes) if m not in MODE_ORDER
    ]

    y_col_map = {
        "Capital Flow ($B)": ("value_b", "Monthly Capital Flow ($ Billions)", "linear"),
        "Modal Share (%)": ("share_pct", "Share of Total Monthly Capital (%)", "linear"),
        "Unit Price ($/kg)": ("unit_price", "Weighted Unit Price ($/kg — Log Scale)", "log"),
    }
    y_col, y_title, y_scale = y_col_map[view_mode]

    fig = go.Figure()
    draw_order = [m for m in ordered_modes if m not in ("Ocean", "Air")] + [
        m for m in ["Ocean", "Air"] if m in ordered_modes
    ]
    rank_map = {m: idx + 1 for idx, m in enumerate(ordered_modes)}

    for mode in draw_order:
        sub = monthly[monthly["shipment_mode"] == mode]
        is_primary = mode in ("Ocean", "Air")
        fig.add_trace(
            go.Scatter(
                x=sub["trade_date"],
                y=sub[y_col],
                mode="lines",
                name=mode,
                legendrank=rank_map[mode],
                line=dict(color=MODE_COLORS.get(mode, "#475569"), width=3.0 if is_primary else 1.6),
                opacity=1.0 if is_primary else 0.7,
                customdata=np.stack(
                    [sub["value_b"], sub["share_pct"], sub["unit_price"].fillna(0.0)], axis=-1
                ),
                hovertemplate=(
                    f"<b>{mode}</b><br>"
                    "Date: %{x|%b %Y}<br>"
                    "Capital Flow: $%{customdata[0]:,.2f}B<br>"
                    "Modal Share: %{customdata[1]:.1f}%<br>"
                    "Weighted Price: $%{customdata[2]:,.2f}/kg<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=10, r=10, t=25, b=10),
        xaxis_title="",
        yaxis=dict(title=y_title, type=y_scale),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="left", x=0, title=""),
    )
    _strip_gridlines(fig)
    st.plotly_chart(fig, use_container_width=True, theme=None)


def render_overview_tab(
    df_filtered: pd.DataFrame, df_no_year: pd.DataFrame, selected_year: str
) -> None:
    if df_filtered.empty:
        st.warning("No trade records match the current filters. Clear one or more sidebar filters.")
        return

    _render_kpis(df_filtered, df_no_year, selected_year)
    st.divider()

    col_left, col_right = st.columns([1.0, 1.25], gap="large")
    with col_left:
        _render_commodity_bar(df_filtered)
    with col_right:
        _render_commodity_mode_heatmap(df_filtered)

    st.divider()
    _render_freight_trends(df_filtered)