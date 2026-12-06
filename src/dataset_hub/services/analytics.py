"""Analytics computations, anomaly detection, summaries, and Plotly figure builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dataset_hub.services.datasets import DatasetName

_COLOR_PALETTE = [
    "#0F766E",
    "#EA580C",
    "#2563EB",
    "#7C3AED",
    "#DB2777",
    "#059669",
    "#D97706",
    "#4F46E5",
]


@dataclass(frozen=True, slots=True)
class KPIMetrics:
    """Summary KPIs computed over an ordered numeric series."""

    latest: float | None
    previous: float | None
    mom_pct: float | None
    yoy_pct: float | None
    mean: float | None
    min_val: float | None
    max_val: float | None
    volatility: float | None
    count: int


def _safe_pct_change(current: float | None, baseline: float | None) -> float | None:
    if current is None or baseline is None or baseline == 0:
        return None
    return round(((current - baseline) / abs(baseline)) * 100.0, 2)


def compute_series_kpis(
    series: pd.Series,
    *,
    yoy_periods: int = 12,
    returns_volatility: bool = False,
) -> KPIMetrics:
    """Compute latest, MoM %, YoY %, summary bounds, and volatility for an ordered series."""
    clean = pd.to_numeric(series, errors="coerce").dropna().reset_index(drop=True)
    n = len(clean)
    if n == 0:
        return KPIMetrics(
            latest=None,
            previous=None,
            mom_pct=None,
            yoy_pct=None,
            mean=None,
            min_val=None,
            max_val=None,
            volatility=None,
            count=0,
        )

    latest = float(clean.iloc[-1])
    previous = float(clean.iloc[-2]) if n >= 2 else None
    yoy_base = float(clean.iloc[-(yoy_periods + 1)]) if n > yoy_periods else None

    if returns_volatility and n >= 2:
        pct_returns = clean.pct_change().dropna() * 100.0
        vol = float(pct_returns.std(ddof=1)) if len(pct_returns) >= 2 else 0.0
    elif n >= 2:
        vol = float(clean.std(ddof=1))
    else:
        vol = 0.0

    return KPIMetrics(
        latest=round(latest, 4),
        previous=round(previous, 4) if previous is not None else None,
        mom_pct=_safe_pct_change(latest, previous),
        yoy_pct=_safe_pct_change(latest, yoy_base),
        mean=round(float(clean.mean()), 4),
        min_val=round(float(clean.min()), 4),
        max_val=round(float(clean.max()), 4),
        volatility=round(vol, 4),
        count=n,
    )


def compute_rolling_average(
    df: pd.DataFrame,
    value_col: str,
    window: int,
    *,
    group_col: str | None = None,
    date_col: str = "date",
) -> pd.Series:
    """Compute a time-ordered rolling mean, optionally partitioned by `group_col`."""
    if window < 1:
        raise ValueError("Rolling window must be >= 1.")
    if df.empty:
        return pd.Series(dtype=float, index=df.index)

    ordered = df.sort_values(date_col) if date_col in df.columns else df.copy()
    if group_col and group_col in ordered.columns:
        rolled = ordered.groupby(group_col, sort=False)[value_col].transform(
            lambda s: s.rolling(window=window, min_periods=1).mean()
        )
    else:
        rolled = ordered[value_col].rolling(window=window, min_periods=1).mean()
    return rolled.reindex(df.index).round(4)


def detect_zscore_anomalies(
    df: pd.DataFrame,
    value_col: str,
    *,
    threshold: float = 2.0,
    group_col: str | None = None,
    use_pct_change: bool = False,
    date_col: str = "date",
) -> pd.DataFrame:
    """Flag rows whose value (or period-over-period return) exceeds `|z| >= threshold`."""
    if threshold <= 0:
        raise ValueError("Z-score threshold must be strictly positive.")
    if df.empty:
        out = df.copy()
        out["z_score"] = pd.Series(dtype=float)
        out["direction"] = pd.Series(dtype=str)
        return out

    work = df.sort_values(date_col).copy() if date_col in df.columns else df.copy()

    def _compute_z(s: pd.Series) -> pd.Series:
        target = s.pct_change() if use_pct_change else s
        std = target.std(ddof=0)
        if pd.isna(std) or std == 0:
            return pd.Series(0.0, index=s.index)
        return (target - target.mean()) / std

    if group_col and group_col in work.columns:
        z_scores = work.groupby(group_col, sort=False)[value_col].transform(_compute_z)
    else:
        z_scores = _compute_z(work[value_col])

    work["z_score"] = z_scores.fillna(0.0).round(3)
    anomalies = work[work["z_score"].abs() >= threshold].copy()
    anomalies["direction"] = anomalies["z_score"].map(lambda z: "spike" if z > 0 else "drop")
    return anomalies.sort_values(by="z_score", key=lambda s: s.abs(), ascending=False).reset_index(
        drop=True
    )


def _empty_figure(title: str, message: str = "No data matches current filters.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#64748B"},
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis={"visible": False},
        yaxis={"visible": False},
        height=420,
    )
    return fig


def build_fuel_trend_figure(
    df: pd.DataFrame,
    *,
    fuel_type: Literal["petrol", "diesel"] = "petrol",
    rolling_window: int = 3,
    highlight_anomalies: bool = True,
    anomaly_threshold: float = 2.0,
) -> go.Figure:
    """Build an interactive multi-metro fuel price trend chart with rolling average & anomalies."""
    value_col = "petrol_inr_per_l" if fuel_type == "petrol" else "diesel_inr_per_l"
    label = "Petrol" if fuel_type == "petrol" else "Diesel"
    title = f"India Metro {label} Price Trend ({rolling_window}-Month Rolling Mean)"

    if df.empty:
        return _empty_figure(title)

    ordered = df.sort_values(["city", "date"]).copy()
    ordered["rolling_avg"] = compute_rolling_average(
        ordered, value_col, window=rolling_window, group_col="city"
    )

    fig = go.Figure()
    cities = list(dict.fromkeys(ordered["city"].tolist()))
    for idx, city in enumerate(cities):
        city_df = ordered[ordered["city"] == city]
        color = _COLOR_PALETTE[idx % len(_COLOR_PALETTE)]
        fig.add_trace(
            go.Scatter(
                x=city_df["date"],
                y=city_df[value_col],
                mode="lines+markers",
                name=city,
                line={"width": 2.2, "color": color},
                marker={"size": 4},
                hovertemplate=(
                    f"<b>{city}</b><br>Date: %{{x|%b %Y}}<br>{label}: ₹%{{y:.2f}}/L<extra></extra>"
                ),
            )
        )
        if len(cities) <= 3:
            fig.add_trace(
                go.Scatter(
                    x=city_df["date"],
                    y=city_df["rolling_avg"],
                    mode="lines",
                    name=f"{city} ({rolling_window}M Avg)",
                    line={"width": 1.6, "dash": "dot", "color": color},
                    opacity=0.75,
                )
            )

    if highlight_anomalies:
        anomalies = detect_zscore_anomalies(
            ordered,
            value_col,
            threshold=anomaly_threshold,
            group_col="city",
        )
        if not anomalies.empty:
            fig.add_trace(
                go.Scatter(
                    x=anomalies["date"],
                    y=anomalies[value_col],
                    mode="markers",
                    name=f"Z-Score Anomalies (|z|≥{anomaly_threshold:.1f})",
                    marker={
                        "size": 11,
                        "color": "#DC2626",
                        "symbol": "diamond",
                        "line": {"width": 1.5, "color": "#FFFFFF"},
                    },
                    text=[
                        f"{row['city']} | z={row['z_score']:+.2f} ({row['direction']})"
                        for _, row in anomalies.iterrows()
                    ],
                    hovertemplate="%{text}<br>Date: %{x|%b %Y}<br>Price: ₹%{y:.2f}/L<extra></extra>",
                )
            )

    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis_title="Month",
        yaxis_title=f"{label} Price (INR / Litre)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=470,
        margin={"t": 85, "l": 55, "r": 25, "b": 45},
    )
    return fig


def build_fuel_comparison_figure(
    df: pd.DataFrame,
    *,
    target_date: pd.Timestamp | str | None = None,
    fuel_type: Literal["petrol", "diesel"] = "petrol",
) -> go.Figure:
    """Build a stacked bar chart decomposing base price, central excise, dealer margin, and state VAT."""
    label = "Petrol" if fuel_type == "petrol" else "Diesel"
    title = f"Metro {label} Retail Price & Tax Breakdown"
    if df.empty:
        return _empty_figure(title)

    chosen_date = pd.Timestamp(target_date) if target_date is not None else df["date"].max()
    snapshot = df[df["date"] == chosen_date].copy()
    if snapshot.empty:
        closest_idx = (df["date"] - chosen_date).abs().idxmin()
        chosen_date = df.loc[closest_idx, "date"]
        snapshot = df[df["date"] == chosen_date].copy()

    base_col = "base_price_petrol_inr" if fuel_type == "petrol" else "base_price_diesel_inr"
    excise_col = (
        "central_excise_petrol_inr" if fuel_type == "petrol" else "central_excise_diesel_inr"
    )
    vat_pct_col = "state_vat_petrol_pct" if fuel_type == "petrol" else "state_vat_diesel_pct"
    retail_col = "petrol_inr_per_l" if fuel_type == "petrol" else "diesel_inr_per_l"

    snapshot["state_vat_inr"] = (
        snapshot[retail_col]
        - snapshot[base_col]
        - snapshot[excise_col]
        - snapshot["dealer_commission_inr"]
    ).clip(lower=0.0)
    snapshot = snapshot.sort_values(retail_col, ascending=False)

    fig = go.Figure(
        data=[
            go.Bar(
                name="Base Refinery + Freight",
                x=snapshot["city"],
                y=snapshot[base_col].round(2),
                marker_color="#0F766E",
            ),
            go.Bar(
                name="Central Excise Duty",
                x=snapshot["city"],
                y=snapshot[excise_col].round(2),
                marker_color="#2563EB",
            ),
            go.Bar(
                name="Dealer Commission",
                x=snapshot["city"],
                y=snapshot["dealer_commission_inr"].round(2),
                marker_color="#D97706",
            ),
            go.Bar(
                name="State VAT / Cess",
                x=snapshot["city"],
                y=snapshot["state_vat_inr"].round(2),
                marker_color="#EA580C",
                customdata=snapshot[vat_pct_col],
                hovertemplate="State VAT: ₹%{y:.2f}/L (%{customdata:.2f}%)<extra></extra>",
            ),
        ]
    )
    fig.update_layout(
        title=f"{title} ({chosen_date:%b %Y})",
        barmode="stack",
        template="plotly_white",
        xaxis_title="Metro City",
        yaxis_title="INR / Litre",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=450,
        margin={"t": 85, "l": 55, "r": 25, "b": 45},
    )
    return fig


def build_exam_pass_figure(
    df: pd.DataFrame,
    *,
    metric: Literal["pass_pct", "median_score_pct"] = "pass_pct",
    group_by: Literal["exam_name", "stream", "gender"] = "exam_name",
) -> go.Figure:
    """Build an interactive multi-year exam performance figure by exam, stream, or gender."""
    metric_label = "Pass Rate (%)" if metric == "pass_pct" else "Median Score (%)"
    title = f"Exam {metric_label} Trajectory by {group_by.replace('_', ' ').title()}"
    if df.empty:
        return _empty_figure(title)

    fig = go.Figure()
    if group_by == "gender":
        yearly = (
            df.groupby("year", as_index=False)[["female_pass_pct", "male_pass_pct", "pass_pct"]]
            .mean()
            .sort_values("year")
        )
        for col, label, color in (
            ("female_pass_pct", "Female Pass %", "#DB2777"),
            ("male_pass_pct", "Male Pass %", "#2563EB"),
            ("pass_pct", "Overall Pass %", "#0F766E"),
        ):
            fig.add_trace(
                go.Scatter(
                    x=yearly["year"],
                    y=yearly[col].round(2),
                    mode="lines+markers",
                    name=label,
                    line={"width": 2.6, "color": color},
                    marker={"size": 7},
                )
            )
    else:
        grouped = (
            df.groupby(["year", group_by], as_index=False)[metric]
            .mean()
            .sort_values(["year", group_by])
        )
        categories = list(dict.fromkeys(grouped[group_by].tolist()))
        for idx, cat in enumerate(categories):
            sub = grouped[grouped[group_by] == cat]
            fig.add_trace(
                go.Scatter(
                    x=sub["year"],
                    y=sub[metric].round(2),
                    mode="lines+markers",
                    name=str(cat),
                    line={"width": 2.5, "color": _COLOR_PALETTE[idx % len(_COLOR_PALETTE)]},
                    marker={"size": 7},
                )
            )

    fig.update_layout(
        title=title,
        template="plotly_white",
        xaxis_title="Academic / Exam Year",
        yaxis_title=metric_label,
        xaxis={"dtick": 1},
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=460,
        margin={"t": 85, "l": 55, "r": 25, "b": 45},
    )
    return fig


def build_crypto_candlestick_or_trend_figure(
    df: pd.DataFrame,
    *,
    symbol: str = "BTC",
    chart_type: Literal["candlestick", "trend"] = "candlestick",
    rolling_window: int = 7,
    highlight_anomalies: bool = True,
    anomaly_threshold: float = 2.0,
) -> go.Figure:
    """Build a Plotly OHLCV candlestick chart (single coin) or normalized/price trend figure."""
    sym_upper = symbol.upper()
    if df.empty:
        return _empty_figure(f"Crypto Market ({sym_upper})")

    if chart_type == "candlestick":
        sub = df[df["symbol"].str.upper() == sym_upper].sort_values("date").copy()
        if sub.empty:
            return _empty_figure(f"{sym_upper} Candlestick Chart")

        sub["sma"] = compute_rolling_average(sub, "close_usd", window=rolling_window)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.74, 0.26],
        )
        fig.add_trace(
            go.Candlestick(
                x=sub["date"],
                open=sub["open_usd"],
                high=sub["high_usd"],
                low=sub["low_usd"],
                close=sub["close_usd"],
                name=f"{sym_upper} OHLC",
                increasing_line_color="#059669",
                decreasing_line_color="#DC2626",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["sma"],
                mode="lines",
                name=f"{rolling_window}D SMA",
                line={"color": "#2563EB", "width": 2},
            ),
            row=1,
            col=1,
        )
        if highlight_anomalies:
            anomalies = detect_zscore_anomalies(
                sub,
                "close_usd",
                threshold=anomaly_threshold,
                use_pct_change=True,
            )
            if not anomalies.empty:
                fig.add_trace(
                    go.Scatter(
                        x=anomalies["date"],
                        y=anomalies["close_usd"],
                        mode="markers",
                        name=f"Return Anomalies (|z|≥{anomaly_threshold:.1f})",
                        marker={
                            "size": 10,
                            "color": "#F59E0B",
                            "symbol": "star",
                            "line": {"width": 1, "color": "#111827"},
                        },
                        text=[f"z={z:+.2f}" for z in anomalies["z_score"]],
                        hovertemplate="%{x|%Y-%m-%d}<br>Close: $%{y:,.4f}<br>%{text}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

        fig.add_trace(
            go.Bar(
                x=sub["date"],
                y=sub["volume_24h_usd"],
                name="24h Volume (USD)",
                marker_color="#64748B",
                opacity=0.7,
            ),
            row=2,
            col=1,
        )
        fig.update_layout(
            title=f"{sym_upper} Daily OHLCV & {rolling_window}-Day SMA",
            template="plotly_white",
            xaxis_rangeslider_visible=False,
            yaxis_title="Price (USD)",
            yaxis2_title="Volume (USD)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            height=540,
            margin={"t": 85, "l": 60, "r": 25, "b": 45},
        )
        return fig

    # Normalized multi-asset trend (base 100 on first available date per symbol)
    ordered = df.sort_values(["symbol", "date"]).copy()
    ordered["indexed_100"] = ordered.groupby("symbol", sort=False)["close_usd"].transform(
        lambda s: (s / s.iloc[0]) * 100.0
    )
    ordered["rolling_indexed"] = compute_rolling_average(
        ordered, "indexed_100", window=rolling_window, group_col="symbol"
    )
    fig = go.Figure()
    symbols = list(dict.fromkeys(ordered["symbol"].tolist()))
    for idx, sym in enumerate(symbols):
        sub = ordered[ordered["symbol"] == sym]
        fig.add_trace(
            go.Scatter(
                x=sub["date"],
                y=sub["rolling_indexed"].round(2),
                mode="lines",
                name=f"{sym} ({rolling_window}D Avg)",
                line={"width": 2.3, "color": _COLOR_PALETTE[idx % len(_COLOR_PALETTE)]},
                customdata=sub["close_usd"],
                hovertemplate=(
                    f"<b>{sym}</b><br>"
                    "Date: %{x|%Y-%m-%d}<br>"
                    "Indexed (Base=100): %{y:.2f}<br>"
                    "Close: $%{customdata:,.4f}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        title=f"Multi-Asset Normalized Performance (Base = 100, {rolling_window}D Smoothed)",
        template="plotly_white",
        xaxis_title="Date",
        yaxis_title="Indexed Price (Base = 100)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=470,
        margin={"t": 85, "l": 55, "r": 25, "b": 45},
    )
    return fig


def build_correlation_heatmap(
    df: pd.DataFrame,
    *,
    numeric_cols: list[str] | None = None,
    title: str = "Feature Correlation Matrix",
) -> go.Figure:
    """Build an annotated Pearson correlation heatmap over selected numeric columns."""
    if df.empty:
        return _empty_figure(title)

    if numeric_cols is None:
        numeric_df = df.select_dtypes(include="number")
    else:
        available = [c for c in numeric_cols if c in df.columns]
        numeric_df = df[available].select_dtypes(include="number")

    # Drop zero-variance columns so correlation doesn't produce all-NaN rows
    non_const_cols = [c for c in numeric_df.columns if numeric_df[c].nunique(dropna=True) > 1]
    if len(non_const_cols) < 2:
        return _empty_figure(title, "Need at least 2 varying numeric columns for correlation.")

    corr = numeric_df[non_const_cols].corr(method="pearson").round(2)
    labels = [c.replace("_", " ").title() for c in corr.columns]
    text_matrix = [[f"{val:.2f}" for val in row] for row in corr.to_numpy()]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1.0,
            zmax=1.0,
            colorscale="RdBu",
            reversescale=True,
            text=text_matrix,
            texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: r = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        height=480,
        margin={"t": 75, "l": 120, "r": 30, "b": 90},
    )
    return fig


def summarize_dataset(dataset: DatasetName, df: pd.DataFrame) -> dict[str, Any]:
    """Generate a structured summary dict for CLI tables and Streamlit statistical insights."""
    if dataset == "fuel":
        monthly = df.groupby("date", as_index=False)[
            ["petrol_inr_per_l", "diesel_inr_per_l", "brent_crude_usd_bbl"]
        ].mean()
        petrol_kpi = compute_series_kpis(monthly["petrol_inr_per_l"], yoy_periods=12)
        diesel_kpi = compute_series_kpis(monthly["diesel_inr_per_l"], yoy_periods=12)
        anomalies = detect_zscore_anomalies(df, "petrol_inr_per_l", threshold=2.0, group_col="city")
        return {
            "dataset": dataset,
            "rows": len(df),
            "entities": int(df["city"].nunique()),
            "date_min": f"{df['date'].min():%Y-%m-%d}",
            "date_max": f"{df['date'].max():%Y-%m-%d}",
            "primary_kpi_label": "Avg Metro Petrol (INR/L)",
            "primary_kpi": petrol_kpi,
            "secondary_kpi_label": "Avg Metro Diesel (INR/L)",
            "secondary_kpi": diesel_kpi,
            "anomaly_count": len(anomalies),
            "top_anomalies": anomalies.head(5),
        }

    if dataset == "exams":
        yearly = (
            df.groupby("year", as_index=False)[["pass_pct", "median_score_pct"]]
            .mean()
            .sort_values("year")
        )
        pass_kpi = compute_series_kpis(yearly["pass_pct"], yoy_periods=1)
        score_kpi = compute_series_kpis(yearly["median_score_pct"], yoy_periods=1)
        anomalies = detect_zscore_anomalies(
            df, "pass_pct", threshold=2.0, group_col="exam_name", date_col="year"
        )
        return {
            "dataset": dataset,
            "rows": len(df),
            "entities": int(df["exam_name"].nunique()),
            "date_min": str(int(df["year"].min())),
            "date_max": str(int(df["year"].max())),
            "primary_kpi_label": "Mean Pass Rate (%)",
            "primary_kpi": pass_kpi,
            "secondary_kpi_label": "Mean Median Score (%)",
            "secondary_kpi": score_kpi,
            "anomaly_count": len(anomalies),
            "top_anomalies": anomalies.head(5),
        }

    # crypto
    primary_sym = "BTC" if (df["symbol"] == "BTC").any() else str(df["symbol"].iloc[0])
    coin_df = df[df["symbol"] == primary_sym].sort_values("date")
    price_kpi = compute_series_kpis(coin_df["close_usd"], yoy_periods=30, returns_volatility=True)
    vol_kpi = compute_series_kpis(coin_df["volume_24h_usd"], yoy_periods=30)
    anomalies = detect_zscore_anomalies(
        df,
        "close_usd",
        threshold=2.0,
        group_col="symbol",
        use_pct_change=True,
    )
    return {
        "dataset": dataset,
        "rows": len(df),
        "entities": int(df["symbol"].nunique()),
        "primary_symbol": primary_sym,
        "date_min": f"{df['date'].min():%Y-%m-%d}",
        "date_max": f"{df['date'].max():%Y-%m-%d}",
        "primary_kpi_label": f"{primary_sym} Close (USD)",
        "primary_kpi": price_kpi,
        "secondary_kpi_label": f"{primary_sym} 24h Volume (USD)",
        "secondary_kpi": vol_kpi,
        "anomaly_count": len(anomalies),
        "top_anomalies": anomalies.head(5),
    }
