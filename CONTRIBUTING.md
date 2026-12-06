# Contributing to India Data Streamlit Hub

Thank you for your interest in contributing! We welcome bug reports, dataset enhancements, analytics improvements, and visualization PRs.

## Development Setup

1. Ensure [uv](https://docs.astral.sh/uv/) and Python 3.11+ are installed.
2. Clone the repository and sync dependencies:
   ```bash
   git clone https://github.com/Ruzen05/india-data-streamlit-hub.git
   cd india-data-streamlit-hub
   uv sync --python 3.12
   ```
3. Run formatting, linting, and tests before submitting a PR:
   ```bash
   uv run ruff format --check .
   uv run ruff check .
   uv run pytest -v
   ```

## Guidelines

- Keep dataset loaders, analytics computations, and Plotly figure builders pure and independent of Streamlit UI calls so they remain easy to test.
- Include unit tests in `tests/` for any new dataset columns, KPI metrics, or chart builders.
- Never hardcode secrets or allow arbitrary external URLs in network fetchers.
- Follow standard Ruff formatting (`line-length = 100`, double quotes) and type annotations (`requires-python = ">=3.11"`).
