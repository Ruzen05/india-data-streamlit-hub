"""Tests for bundled dataset loading, validation, filtering, analytics, and Plotly builders."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import pytest

from dataset_hub.services.analytics import (
    build_correlation_heatmap,
    build_crypto_candlestick_or_trend_figure,
    build_exam_pass_figure,
    build_fuel_comparison_figure,
    build_fuel_trend_figure,
    compute_rolling_average,
    compute_series_kpis,
    detect_zscore_anomalies,
    summarize_dataset,
)
from dataset_hub.services.datasets import (
    DatasetValidationError,
    filter_crypto_market,
    filter_exam_statistics,
    filter_fuel_prices,
    load_crypto_market,
    load_dataset,
    load_exam_statistics,
    load_fuel_prices,
    resolve_dataset_name,
    validate_dataframe,
)


def test_all_bundled_datasets_load_and_validate() -> None:
    fuel_df = load_fuel_prices()
    exams_df = load_exam_statistics()
    crypto_df = load_crypto_market()

    assert len(fuel_df) == 480
    assert set(fuel_df["city"].unique()) == {
        "Delhi",
        "Mumbai",
        "Chennai",
        "Kolkata",
        "Bengaluru",
        "Hyderabad",
        "Pune",
        "Ahmedabad",
    }
    assert pd.api.types.is_datetime64_any_dtype(fuel_df["date"])

    assert len(exams_df) == 480
    assert exams_df["year"].min() == 2021
    assert exams_df["year"].max() == 2026
    assert (exams_df["passed"] <= exams_df["appeared"]).all()

    assert len(crypto_df) == 1825
    assert set(crypto_df["symbol"].unique()) == {"BTC", "ETH", "SOL", "MATIC", "LINK"}
    assert (crypto_df["low_usd"] <= crypto_df["high_usd"]).all()


def test_dataset_aliases_and_unknown_error() -> None:
    assert resolve_dataset_name("india_fuel_prices") == "fuel"
    assert resolve_dataset_name("Exam Statistics") == "exams"
    assert resolve_dataset_name("crypto-market-daily") == "crypto"

    assert len(load_dataset("fuel")) == 480
    with pytest.raises(ValueError, match="Unknown dataset"):
        resolve_dataset_name("nonexistent_dataset")


def test_validate_dataframe_rejects_bad_inputs() -> None:
    fuel_df = load_fuel_prices().head(5)
    with pytest.raises(DatasetValidationError, match="missing required columns"):
        validate_dataframe(fuel_df.drop(columns=["city"]), "fuel")

    bad_fuel = fuel_df.copy()
    bad_fuel.loc[0, "petrol_inr_per_l"] = -10.0
    with pytest.raises(DatasetValidationError, match="strictly positive"):
        validate_dataframe(bad_fuel, "fuel")

    exams_df = load_exam_statistics().head(5)
    bad_exams = exams_df.copy()
    bad_exams.loc[0, "appeared"] = bad_exams.loc[0, "registered"] + 100
    with pytest.raises(DatasetValidationError, match="exceed registered"):
        validate_dataframe(bad_exams, "exams")

    crypto_df = load_crypto_market().head(5)
    bad_crypto = crypto_df.copy()
    bad_crypto.loc[0, "low_usd"] = bad_crypto.loc[0, "high_usd"] + 50.0
    with pytest.raises(DatasetValidationError, match="exceed high_usd"):
        validate_dataframe(bad_crypto, "crypto")


def test_filters_narrow_datasets_accurately() -> None:
    fuel = filter_fuel_prices(
        load_fuel_prices(),
        cities=["Delhi", "Mumbai"],
        start_date="2024-01-01",
        end_date="2024-12-01",
    )
    assert set(fuel["city"].unique()) == {"Delhi", "Mumbai"}
    assert len(fuel) == 24

    exams = filter_exam_statistics(
        load_exam_statistics(),
        exams=["JEE Main"],
        states=["Maharashtra"],
        year_range=(2023, 2025),
    )
    assert len(exams) == 3
    assert set(exams["exam_name"]) == {"JEE Main"}

    crypto = filter_crypto_market(
        load_crypto_market(),
        symbols=["btc", "eth"],
        start_date="2026-11-01",
    )
    assert set(crypto["symbol"].unique()) == {"BTC", "ETH"}
    assert crypto["date"].min() >= pd.Timestamp("2026-11-01")


def test_kpi_math_and_rolling_averages() -> None:
    series = pd.Series([100.0, 110.0, 121.0, 133.1])
    kpi = compute_series_kpis(series, yoy_periods=3, returns_volatility=True)

    assert kpi.latest == 133.1
    assert kpi.previous == 121.0
    assert kpi.mom_pct == 10.0
    assert kpi.yoy_pct == 33.1
    assert kpi.min_val == 100.0
    assert kpi.max_val == 133.1
    assert kpi.volatility == 0.0  # Constant +10% returns => 0 return std
    assert kpi.count == 4

    empty_kpi = compute_series_kpis(pd.Series(dtype=float))
    assert empty_kpi.latest is None
    assert empty_kpi.count == 0

    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=6, freq="D"),
            "symbol": ["BTC", "BTC", "BTC", "ETH", "ETH", "ETH"],
            "close_usd": [10.0, 20.0, 30.0, 100.0, 200.0, 300.0],
        }
    )
    rolled = compute_rolling_average(df, "close_usd", window=2, group_col="symbol")
    assert rolled.tolist() == [10.0, 15.0, 25.0, 100.0, 150.0, 250.0]


def test_zscore_anomaly_detection() -> None:
    df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=12, freq="D"),
            "city": ["Delhi"] * 12,
            "price": [100.0] * 11 + [160.0],
        }
    )
    anomalies = detect_zscore_anomalies(df, "price", threshold=2.0, group_col="city")
    assert len(anomalies) == 1
    assert anomalies.loc[0, "price"] == 160.0
    assert anomalies.loc[0, "direction"] == "spike"
    assert anomalies.loc[0, "z_score"] >= 2.0

    # Constant values should yield zero anomalies without NaN/ZeroDivision errors
    const_df = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=5, freq="D"),
            "city": ["Pune"] * 5,
            "price": [95.0] * 5,
        }
    )
    assert detect_zscore_anomalies(const_df, "price", group_col="city").empty


def test_all_plotly_figures_build_and_serialize() -> None:
    fuel_df = filter_fuel_prices(load_fuel_prices(), cities=["Delhi", "Mumbai", "Hyderabad"])
    exams_df = load_exam_statistics()
    crypto_df = load_crypto_market()

    figures: list[go.Figure] = [
        build_fuel_trend_figure(fuel_df, fuel_type="petrol", rolling_window=3),
        build_fuel_comparison_figure(fuel_df, fuel_type="diesel"),
        build_exam_pass_figure(exams_df, metric="pass_pct", group_by="exam_name"),
        build_exam_pass_figure(exams_df, metric="median_score_pct", group_by="gender"),
        build_crypto_candlestick_or_trend_figure(
            crypto_df, symbol="BTC", chart_type="candlestick", rolling_window=7
        ),
        build_crypto_candlestick_or_trend_figure(
            crypto_df, symbol="BTC", chart_type="trend", rolling_window=7
        ),
        build_correlation_heatmap(fuel_df, title="Fuel Correlation"),
    ]

    for fig in figures:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1
        fig_dict = fig.to_dict()
        assert "data" in fig_dict and "layout" in fig_dict
        parsed = json.loads(fig.to_json())
        assert len(parsed["data"]) >= 1

    # Empty input returns valid annotated empty figures
    empty_fig = build_fuel_trend_figure(fuel_df.iloc[0:0])
    assert isinstance(empty_fig, go.Figure)
    assert len(empty_fig.data) == 0

    # Summaries run cleanly for all 3 datasets
    assert summarize_dataset("fuel", fuel_df)["rows"] == len(fuel_df)
    assert summarize_dataset("exams", exams_df)["rows"] == len(exams_df)
    assert summarize_dataset("crypto", crypto_df)["rows"] == len(crypto_df)
