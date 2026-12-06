"""Interactive multi-tab Streamlit dashboard for India Data Streamlit Hub."""

from __future__ import annotations

from datetime import date
from typing import Literal

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from dataset_hub.services.analytics import (
    KPIMetrics,
    build_correlation_heatmap,
    build_crypto_candlestick_or_trend_figure,
    build_exam_pass_figure,
    build_fuel_comparison_figure,
    build_fuel_trend_figure,
    compute_series_kpis,
    detect_zscore_anomalies,
    summarize_dataset,
)
from dataset_hub.services.datasets import (
    DATASET_SPECS,
    DatasetName,
    filter_crypto_market,
    filter_exam_statistics,
    filter_fuel_prices,
    load_crypto_market,
    load_exam_statistics,
    load_fuel_prices,
)
from dataset_hub.services.live_crypto import LiveCryptoResult, fetch_live_crypto_snapshot

DATASET_OPTIONS: dict[str, DatasetName] = {
    "India Fuel Prices": "fuel",
    "Exam Statistics": "exams",
    "Crypto Market Trends": "crypto",
}


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a filtered DataFrame to UTF-8 CSV bytes for Streamlit downloads."""
    return df.to_csv(index=False).encode("utf-8")


def format_delta(value: float | None, suffix: str = "%") -> str | None:
    """Format a numeric KPI delta safely for `st.metric`."""
    if value is None:
        return None
    return f"{value:+.2f}{suffix}"


def build_insights_bullets(dataset: DatasetName, df: pd.DataFrame) -> list[str]:
    """Generate concise statistical insight bullets from a filtered dataset."""
    if df.empty:
        return ["No records match the active filters. Broaden your selection to view insights."]

    summary = summarize_dataset(dataset, df)
    kpi: KPIMetrics = summary["primary_kpi"]
    bullets: list[str] = [
        f"**Coverage:** {summary['rows']:,} rows across {summary['entities']} tracked groups "
        f"({summary['date_min']} to {summary['date_max']})."
    ]
    if kpi.latest is not None and kpi.mean is not None:
        bullets.append(
            f"**{summary['primary_kpi_label']}:** Latest `{kpi.latest:,.2f}` vs period mean "
            f"`{kpi.mean:,.2f}` (range `{kpi.min_val:,.2f}` - `{kpi.max_val:,.2f}`)."
        )
    if kpi.mom_pct is not None or kpi.yoy_pct is not None:
        mom_str = f"{kpi.mom_pct:+.2f}%" if kpi.mom_pct is not None else "N/A"
        yoy_str = f"{kpi.yoy_pct:+.2f}%" if kpi.yoy_pct is not None else "N/A"
        bullets.append(f"**Momentum:** Period-over-period `{mom_str}` | YoY/Trailing `{yoy_str}`.")
    if kpi.volatility is not None:
        unit = "% daily return std" if dataset == "crypto" else "std dev"
        bullets.append(f"**Volatility:** `{kpi.volatility:.2f}` ({unit}).")
    bullets.append(
        f"**Anomalies Detected (|z| ≥ 2.0):** `{summary['anomaly_count']}` observations flagged."
    )
    return bullets


def merge_live_crypto_snapshot(
    historical_df: pd.DataFrame,
    live_result: LiveCryptoResult,
) -> pd.DataFrame:
    """Overlay live CoinGecko snapshot rows onto the historical crypto DataFrame."""
    if live_result.data.empty:
        return historical_df
    live_rows = live_result.data.copy()
    live_rows["open_usd"] = live_rows["close_usd"]
    aligned = live_rows[
        [
            "date",
            "symbol",
            "name",
            "open_usd",
            "high_usd",
            "low_usd",
            "close_usd",
            "volume_24h_usd",
            "market_cap_usd",
        ]
    ]
    combined = pd.concat([historical_df, aligned], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date", "symbol"], keep="last")
    return combined.sort_values(["date", "symbol"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _cached_load_fuel() -> pd.DataFrame:
    return load_fuel_prices()


@st.cache_data(show_spinner=False)
def _cached_load_exams() -> pd.DataFrame:
    return load_exam_statistics()


@st.cache_data(show_spinner=False)
def _cached_load_crypto() -> pd.DataFrame:
    return load_crypto_market()


def _render_insights_and_download(
    dataset: DatasetName,
    filtered_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    download_filename: str,
) -> None:
    st.subheader("Statistical Insights")
    for bullet in build_insights_bullets(dataset, filtered_df):
        st.markdown(f"- {bullet}")

    col_anom, col_dl = st.columns([3, 1])
    with col_anom:
        st.markdown("**Flagged Z-Score Anomalies**")
        if anomalies_df.empty:
            st.info("No statistical anomalies detected for the current filter window.")
        else:
            st.dataframe(anomalies_df.head(15), use_container_width=True, hide_index=True)
    with col_dl:
        st.markdown("**Export Filtered Slice**")
        st.download_button(
            label="Download Filtered CSV",
            data=dataframe_to_csv_bytes(filtered_df),
            file_name=download_filename,
            mime="text/csv",
            use_container_width=True,
        )

    with st.expander("Preview Filtered Records", expanded=False):
        st.dataframe(filtered_df.head(200), use_container_width=True, hide_index=True)


def render_fuel_view() -> None:
    """Render sidebar filters, KPI cards, Plotly charts, and insights for India Fuel Prices."""
    raw_df = _cached_load_fuel()
    all_cities = sorted(raw_df["city"].unique().tolist())
    min_dt: date = raw_df["date"].min().date()
    max_dt: date = raw_df["date"].max().date()

    with st.sidebar:
        st.subheader("Fuel Filters")
        selected_cities = st.multiselect(
            "Metro Cities",
            options=all_cities,
            default=["Delhi", "Mumbai", "Bengaluru", "Chennai"],
        )
        fuel_type: Literal["petrol", "diesel"] = st.radio(
            "Fuel Type",
            options=["petrol", "diesel"],
            format_func=lambda x: x.title(),
            horizontal=True,
        )
        date_bounds = st.date_input(
            "Date Range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        rolling_window = st.slider("Rolling Average (Months)", min_value=2, max_value=12, value=3)
        show_anomalies = st.checkbox("Highlight Z-Score Anomalies", value=True)

    start_d, end_d = (
        date_bounds
        if isinstance(date_bounds, tuple) and len(date_bounds) == 2
        else (min_dt, max_dt)
    )
    filtered = filter_fuel_prices(
        raw_df,
        cities=selected_cities,
        start_date=start_d,
        end_date=end_d,
    )

    if filtered.empty:
        st.warning("No fuel price records match your current selection.")
        return

    monthly = filtered.groupby("date", as_index=False)[
        ["petrol_inr_per_l", "diesel_inr_per_l", "brent_crude_usd_bbl", "usdinr_rate"]
    ].mean()
    petrol_kpi = compute_series_kpis(monthly["petrol_inr_per_l"], yoy_periods=12)
    diesel_kpi = compute_series_kpis(monthly["diesel_inr_per_l"], yoy_periods=12)
    brent_kpi = compute_series_kpis(monthly["brent_crude_usd_bbl"], yoy_periods=12)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Latest Avg Petrol",
        f"₹{petrol_kpi.latest:.2f}/L" if petrol_kpi.latest else "N/A",
        delta=format_delta(petrol_kpi.mom_pct, "% MoM"),
    )
    c2.metric(
        "Latest Avg Diesel",
        f"₹{diesel_kpi.latest:.2f}/L" if diesel_kpi.latest else "N/A",
        delta=format_delta(diesel_kpi.mom_pct, "% MoM"),
    )
    c3.metric(
        "Brent Crude Benchmark",
        f"${brent_kpi.latest:.2f}/bbl" if brent_kpi.latest else "N/A",
        delta=format_delta(brent_kpi.yoy_pct, "% YoY"),
    )
    c4.metric(
        "Petrol Price Volatility",
        f"₹{petrol_kpi.volatility:.2f}" if petrol_kpi.volatility is not None else "N/A",
        delta=f"{len(filtered):,} rows",
        delta_color="off",
    )

    val_col = "petrol_inr_per_l" if fuel_type == "petrol" else "diesel_inr_per_l"
    anomalies = detect_zscore_anomalies(filtered, val_col, threshold=2.0, group_col="city")

    tab_trend, tab_tax, tab_insights = st.tabs(
        ["Price Trends & Rolling Avg", "Tax Breakdown & Correlation", "Insights & Export"]
    )
    with tab_trend:
        st.plotly_chart(
            build_fuel_trend_figure(
                filtered,
                fuel_type=fuel_type,
                rolling_window=rolling_window,
                highlight_anomalies=show_anomalies,
            ),
            use_container_width=True,
        )
    with tab_tax:
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(
                build_fuel_comparison_figure(filtered, fuel_type=fuel_type),
                use_container_width=True,
            )
        with col_b:
            st.plotly_chart(
                build_correlation_heatmap(
                    filtered,
                    numeric_cols=[
                        "petrol_inr_per_l",
                        "diesel_inr_per_l",
                        "brent_crude_usd_bbl",
                        "usdinr_rate",
                        "central_excise_petrol_inr",
                        "state_vat_petrol_pct",
                    ],
                    title="Fuel, Crude & Tax Correlation",
                ),
                use_container_width=True,
            )
    with tab_insights:
        _render_insights_and_download("fuel", filtered, anomalies, "india_fuel_prices_filtered.csv")


def render_exams_view() -> None:
    """Render sidebar filters, KPI cards, Plotly charts, and insights for Exam Statistics."""
    raw_df = _cached_load_exams()
    all_exams = sorted(raw_df["exam_name"].unique().tolist())
    all_states = sorted(raw_df["state"].unique().tolist())
    all_streams = sorted(raw_df["stream"].unique().tolist())
    min_year = int(raw_df["year"].min())
    max_year = int(raw_df["year"].max())

    with st.sidebar:
        st.subheader("Exam Filters")
        selected_exams = st.multiselect("Exams", options=all_exams, default=all_exams)
        selected_states = st.multiselect("States", options=all_states, default=all_states)
        selected_streams = st.multiselect("Streams", options=all_streams, default=all_streams)
        year_bounds = st.slider(
            "Year Range",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
        )
        metric_choice: Literal["pass_pct", "median_score_pct"] = st.radio(
            "Primary Metric",
            options=["pass_pct", "median_score_pct"],
            format_func=lambda m: "Pass Rate (%)" if m == "pass_pct" else "Median Score (%)",
        )
        group_by: Literal["exam_name", "stream", "gender"] = st.selectbox(
            "Group Trajectory By",
            options=["exam_name", "stream", "gender"],
            format_func=lambda g: g.replace("_", " ").title(),
        )

    filtered = filter_exam_statistics(
        raw_df,
        exams=selected_exams,
        states=selected_states,
        streams=selected_streams,
        year_range=year_bounds,
    )
    if filtered.empty:
        st.warning("No exam records match your current selection.")
        return

    yearly = (
        filtered.groupby("year", as_index=False)[
            ["pass_pct", "median_score_pct", "female_share_pct"]
        ]
        .mean()
        .sort_values("year")
    )
    pass_kpi = compute_series_kpis(yearly["pass_pct"], yoy_periods=1)
    score_kpi = compute_series_kpis(yearly["median_score_pct"], yoy_periods=1)
    total_appeared = int(filtered["appeared"].sum())
    avg_female_share = float(filtered["female_share_pct"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Latest Mean Pass %",
        f"{pass_kpi.latest:.2f}%" if pass_kpi.latest is not None else "N/A",
        delta=format_delta(pass_kpi.mom_pct, "% YoY"),
    )
    c2.metric(
        "Latest Median Score",
        f"{score_kpi.latest:.2f}%" if score_kpi.latest is not None else "N/A",
        delta=format_delta(score_kpi.mom_pct, "% YoY"),
    )
    c3.metric(
        "Total Appeared",
        f"{total_appeared:,}",
        delta=f"{len(filtered):,} cohorts",
        delta_color="off",
    )
    c4.metric("Avg Female Participation", f"{avg_female_share:.1f}%")

    anomalies = detect_zscore_anomalies(
        filtered, metric_choice, threshold=2.0, group_col="exam_name", date_col="year"
    )

    tab_traj, tab_corr, tab_insights = st.tabs(
        ["Pass & Score Trajectories", "Metric Correlation", "Insights & Export"]
    )
    with tab_traj:
        st.plotly_chart(
            build_exam_pass_figure(filtered, metric=metric_choice, group_by=group_by),
            use_container_width=True,
        )
    with tab_corr:
        st.plotly_chart(
            build_correlation_heatmap(
                filtered,
                numeric_cols=[
                    "registered",
                    "appeared",
                    "passed",
                    "pass_pct",
                    "median_score_pct",
                    "female_share_pct",
                    "female_pass_pct",
                    "male_pass_pct",
                ],
                title="Exam Participation & Outcome Correlations",
            ),
            use_container_width=True,
        )
    with tab_insights:
        _render_insights_and_download("exams", filtered, anomalies, "exam_statistics_filtered.csv")


def render_crypto_view() -> None:
    """Render sidebar filters, live CoinGecko option, KPI cards, Plotly charts, and insights."""
    raw_df = _cached_load_crypto()
    all_symbols = sorted(raw_df["symbol"].unique().tolist())
    min_dt: date = raw_df["date"].min().date()
    max_dt: date = raw_df["date"].max().date()

    with st.sidebar:
        st.subheader("Crypto Filters")
        selected_symbols = st.multiselect("Assets", options=all_symbols, default=all_symbols)
        focus_symbol = st.selectbox(
            "Candlestick Focus Asset",
            options=selected_symbols or all_symbols,
            index=0,
        )
        chart_type: Literal["candlestick", "trend"] = st.radio(
            "Chart Mode",
            options=["candlestick", "trend"],
            format_func=lambda c: (
                "OHLC Candlestick" if c == "candlestick" else "Multi-Asset Indexed Trend"
            ),
        )
        date_bounds = st.date_input(
            "Date Range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        rolling_window = st.slider("Rolling SMA (Days)", min_value=3, max_value=30, value=7)
        show_anomalies = st.checkbox("Highlight Return Anomalies", value=True)
        refresh_live = st.button("Refresh Live CoinGecko Snapshot", use_container_width=True)

    working_df = raw_df
    if refresh_live:
        result = fetch_live_crypto_snapshot(
            symbols=selected_symbols or all_symbols, force_refresh=True
        )
        working_df = merge_live_crypto_snapshot(raw_df, result)
        if result.warning:
            st.warning(result.warning)
        else:
            st.success(
                f"Loaded {len(result.data)} live assets from {result.source} "
                f"at {result.fetched_at:%Y-%m-%d %H:%M UTC}."
            )

    start_d, end_d = (
        date_bounds
        if isinstance(date_bounds, tuple) and len(date_bounds) == 2
        else (min_dt, max_dt)
    )
    filtered = filter_crypto_market(
        working_df,
        symbols=selected_symbols,
        start_date=start_d,
        end_date=end_d,
    )
    if filtered.empty:
        st.warning("No crypto market records match your current selection.")
        return

    focus_df = filtered[filtered["symbol"] == focus_symbol].sort_values("date")
    price_kpi = compute_series_kpis(focus_df["close_usd"], yoy_periods=30, returns_volatility=True)
    vol_kpi = compute_series_kpis(focus_df["volume_24h_usd"], yoy_periods=30)
    mcap_latest = float(focus_df["market_cap_usd"].iloc[-1]) if not focus_df.empty else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"{focus_symbol} Latest Close",
        f"${price_kpi.latest:,.2f}" if price_kpi.latest is not None else "N/A",
        delta=format_delta(price_kpi.mom_pct, "% 1D"),
    )
    c2.metric(
        f"{focus_symbol} 30D Change",
        f"{price_kpi.yoy_pct:+.2f}%" if price_kpi.yoy_pct is not None else "N/A",
    )
    c3.metric(
        f"{focus_symbol} 24h Volume",
        f"${vol_kpi.latest / 1e9:,.2f}B" if vol_kpi.latest is not None else "N/A",
        delta=f"MCap ${mcap_latest / 1e9:,.1f}B",
        delta_color="off",
    )
    c4.metric(
        f"{focus_symbol} Daily Return Volatility",
        f"{price_kpi.volatility:.2f}%" if price_kpi.volatility is not None else "N/A",
    )

    anomalies = detect_zscore_anomalies(
        filtered, "close_usd", threshold=2.0, group_col="symbol", use_pct_change=True
    )

    tab_chart, tab_corr, tab_insights = st.tabs(
        ["Price & Volume Chart", "Asset Correlation Matrix", "Insights & Export"]
    )
    with tab_chart:
        st.plotly_chart(
            build_crypto_candlestick_or_trend_figure(
                filtered,
                symbol=focus_symbol,
                chart_type=chart_type,
                rolling_window=rolling_window,
                highlight_anomalies=show_anomalies,
            ),
            use_container_width=True,
        )
    with tab_corr:
        pivot = filtered.pivot_table(index="date", columns="symbol", values="close_usd")
        st.plotly_chart(
            build_correlation_heatmap(
                pivot,
                numeric_cols=list(pivot.columns),
                title="Cross-Asset Closing Price Correlation",
            ),
            use_container_width=True,
        )
    with tab_insights:
        _render_insights_and_download("crypto", filtered, anomalies, "crypto_market_filtered.csv")


def main() -> None:
    """Entry point for the Streamlit dashboard application."""
    load_dotenv()
    st.set_page_config(
        page_title="India Data Streamlit Hub",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("India Data Streamlit Hub")
    st.caption(
        "Interactive analytics across Indian metro fuel prices, competitive & board exam outcomes, "
        "and daily crypto market trends."
    )

    with st.sidebar:
        st.header("Dataset Explorer")
        selected_label = st.selectbox(
            "Choose Dataset",
            options=list(DATASET_OPTIONS.keys()),
            index=0,
        )
        dataset_key = DATASET_OPTIONS[selected_label]
        st.info(DATASET_SPECS[dataset_key].description)
        st.divider()

    if dataset_key == "fuel":
        render_fuel_view()
    elif dataset_key == "exams":
        render_exams_view()
    else:
        render_crypto_view()


if __name__ == "__main__":
    main()
