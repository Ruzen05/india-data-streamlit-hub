"""Service layer for dataset loading, analytics, Plotly charts, and live CoinGecko sync."""

from __future__ import annotations

from dataset_hub.services.analytics import (
    KPIMetrics,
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
    DATASET_SPECS,
    DatasetName,
    DatasetSpec,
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
from dataset_hub.services.live_crypto import (
    LiveCryptoResult,
    clear_live_crypto_cache,
    fetch_live_crypto_snapshot,
    fetch_live_crypto_snapshot_async,
    validate_safe_coingecko_url,
)

__all__ = [
    "DATASET_SPECS",
    "DatasetName",
    "DatasetSpec",
    "DatasetValidationError",
    "KPIMetrics",
    "LiveCryptoResult",
    "build_correlation_heatmap",
    "build_crypto_candlestick_or_trend_figure",
    "build_exam_pass_figure",
    "build_fuel_comparison_figure",
    "build_fuel_trend_figure",
    "clear_live_crypto_cache",
    "compute_rolling_average",
    "compute_series_kpis",
    "detect_zscore_anomalies",
    "fetch_live_crypto_snapshot",
    "fetch_live_crypto_snapshot_async",
    "filter_crypto_market",
    "filter_exam_statistics",
    "filter_fuel_prices",
    "load_crypto_market",
    "load_dataset",
    "load_exam_statistics",
    "load_fuel_prices",
    "resolve_dataset_name",
    "summarize_dataset",
    "validate_dataframe",
    "validate_safe_coingecko_url",
]
