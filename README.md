# India Data Streamlit Hub (`dataset-hub`)

[![CI](https://github.com/Ruzen05/india-data-streamlit-hub/actions/workflows/ci.yml/badge.svg)](https://github.com/Ruzen05/india-data-streamlit-hub/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-teal.svg)](LICENSE)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://docs.astral.sh/ruff/)

An interactive, portfolio-grade analytics hub built with **Pandas**, **Plotly**, **Streamlit**, **httpx**, and **Typer + Rich**. Explore multi-year Indian metro fuel prices, competitive & board exam outcomes, and daily crypto market OHLCV trends — complete with rolling averages, z-score anomaly detection, correlation heatmaps, optional SSRF-safe live CoinGecko refresh, and one-click CSV exports.

---

## Architecture

```mermaid
flowchart LR
    CSV["Bundled Curated CSVs\n(src/dataset_hub/data/)"] --> Load["Typed Loaders & Validators\n(services/datasets.py)"]
    API["Optional CoinGecko v3 API\n(services/live_crypto.py via httpx)"] -->|"SSRF Guard + Cache Fallback"| Load
    Load --> Analytics["Pandas Analytics & Anomaly Engine\n(services/analytics.py)"]
    Analytics --> Plotly["Plotly Figure Builders\n(5 Interactive Charts)"]
    Plotly --> UI["Streamlit Multi-Tab Dashboard\n(app.py)"]
    Analytics --> CLI["Typer + Rich CLI\n(cli.py: run / summary / export)"]
```

---

## Bundled Datasets

| Dataset | File | Coverage | Key Dimensions & Metrics |
| :--- | :--- | :--- | :--- |
| **India Fuel Prices** | `india_fuel_prices.csv` | 2022–2026 monthly (480 rows, 8 metros) | Petrol & diesel retail prices (`INR/L`), Brent crude (`USD/bbl`), `USD/INR`, base refinery cost, central excise duty, state VAT % |
| **Exam Statistics** | `exam_statistics.csv` | 2021–2026 annual (480 rows, 6 exams × 8 states) | CBSE Class XII, State Board, JEE Main, NEET UG, GATE, UPSC CSE; registrations, appeared, pass %, median score, stream & gender splits |
| **Crypto Market Trends** | `crypto_market_daily.csv` | 365 daily snapshots (1,825 rows, 5 assets) | `BTC`, `ETH`, `SOL`, `MATIC`, `LINK` daily OHLCV, 24h volume, market cap + optional live CoinGecko API snapshot |

---

## Quickstart

### 1. Install with `uv`

```bash
git clone https://github.com/Ruzen05/india-data-streamlit-hub.git
cd india-data-streamlit-hub
uv sync --python 3.12
```

### 2. Launch the Streamlit Dashboard

```bash
# Via Typer CLI
uv run dataset-hub run --port 8501

# Or directly via module entry point
uv run python -m dataset_hub run --port 8501
```

Open `http://127.0.0.1:8501` in your browser. Use the sidebar to switch between **India Fuel Prices**, **Exam Statistics**, and **Crypto Market Trends**, adjust rolling windows and filters, inspect statistical insights, and export filtered CSV slices.

---

## CLI Reference (`dataset-hub`)

```bash
# Inspect dataset overview, KPIs, MoM/YoY deltas, volatility, and anomaly counts
uv run dataset-hub summary fuel
uv run dataset-hub summary exams
uv run dataset-hub summary crypto

# Validate and export a filtered slice to CSV or JSON
uv run dataset-hub export fuel --city Mumbai --out exports/mumbai_fuel.csv
uv run dataset-hub export crypto --symbol BTC --format json --out exports/btc.json
uv run dataset-hub export exams --year 2026 --out exports/exams_2026.csv

# Launch Streamlit dashboard on a custom port/host
uv run dataset-hub run --host 0.0.0.0 --port 8501 --headless
```

---

## Docker & Docker Compose

```bash
docker compose up --build
```

The container exposes port `8501`, runs as a non-root user (`appuser`), includes a `/_stcore/health` healthcheck, and reads optional configuration from `.env.example`.

---

## Development & CI

Quality checks are enforced automatically in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) across Python `3.11` and `3.12`:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -v
```

---

## License

Licensed under the [MIT License](LICENSE) © 2026 Ruzen05.
