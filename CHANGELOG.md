# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-06

### Added
- Initial release of `dataset_hub` (`india-data-streamlit-hub`).
- Bundled three curated CSV datasets:
  - `india_fuel_prices.csv` (2022–2026 monthly metro petrol & diesel prices with crude & tax breakdown)
  - `exam_statistics.csv` (multi-year competitive and board exam registrations, pass percentages, and gender/stream splits)
  - `crypto_market_daily.csv` (multi-asset daily OHLCV, market cap, and 24h volume)
- Implemented typed dataset loaders, validators, and multi-dimensional filters in `dataset_hub.services.datasets`.
- Implemented KPI calculators, rolling averages, z-score anomaly detection, and 5 Plotly figure builders in `dataset_hub.services.analytics`.
- Implemented SSRF-safe CoinGecko live snapshot fetcher with timeout and bundled CSV cache fallback in `dataset_hub.services.live_crypto`.
- Built multi-tab Streamlit dashboard (`dataset_hub.app`) and Typer + Rich CLI (`dataset-hub run`, `summary`, `export`).
- Added unit and smoke test suites, Dockerfile, Docker Compose, and GitHub Actions CI workflow.
