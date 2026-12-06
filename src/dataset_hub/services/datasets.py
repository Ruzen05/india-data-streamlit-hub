"""Typed CSV dataset loaders, schema validators, and multi-dimensional filters."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from importlib import resources
from pathlib import Path
from typing import Literal

import pandas as pd

DatasetName = Literal["fuel", "exams", "crypto"]


class DatasetValidationError(ValueError):
    """Raised when a dataset fails schema or invariant validation."""


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Metadata and schema definition for a bundled dataset."""

    key: DatasetName
    display_name: str
    filename: str
    description: str
    required_columns: tuple[str, ...]
    date_column: str | None


DATASET_SPECS: dict[DatasetName, DatasetSpec] = {
    "fuel": DatasetSpec(
        key="fuel",
        display_name="India Fuel Prices",
        filename="india_fuel_prices.csv",
        description=(
            "Monthly petrol and diesel retail prices across 8 major Indian metros "
            "(2022-2026) with Brent crude benchmark, USD/INR rate, and central/state tax breakdown."
        ),
        required_columns=(
            "date",
            "city",
            "state",
            "petrol_inr_per_l",
            "diesel_inr_per_l",
            "brent_crude_usd_bbl",
            "usdinr_rate",
            "base_price_petrol_inr",
            "base_price_diesel_inr",
            "central_excise_petrol_inr",
            "central_excise_diesel_inr",
            "state_vat_petrol_pct",
            "state_vat_diesel_pct",
            "dealer_commission_inr",
        ),
        date_column="date",
    ),
    "exams": DatasetSpec(
        key="exams",
        display_name="Exam Statistics",
        filename="exam_statistics.csv",
        description=(
            "Multi-year Indian competitive and board exam registrations, attendance, pass rates, "
            "median scores, and gender/stream splits across states (2021-2026)."
        ),
        required_columns=(
            "year",
            "exam_name",
            "exam_category",
            "state",
            "stream",
            "registered",
            "appeared",
            "passed",
            "pass_pct",
            "median_score_pct",
            "female_share_pct",
            "male_share_pct",
            "female_pass_pct",
            "male_pass_pct",
        ),
        date_column=None,
    ),
    "crypto": DatasetSpec(
        key="crypto",
        display_name="Crypto Market Trends",
        filename="crypto_market_daily.csv",
        description=(
            "Daily OHLCV prices, 24h trading volume, and market capitalization for BTC, ETH, "
            "SOL, MATIC, and LINK with optional live CoinGecko refresh."
        ),
        required_columns=(
            "date",
            "symbol",
            "name",
            "open_usd",
            "high_usd",
            "low_usd",
            "close_usd",
            "volume_24h_usd",
            "market_cap_usd",
        ),
        date_column="date",
    ),
}

DATASET_ALIASES: dict[str, DatasetName] = {
    "fuel": "fuel",
    "fuel_prices": "fuel",
    "india_fuel_prices": "fuel",
    "india fuel prices": "fuel",
    "exams": "exams",
    "exam": "exams",
    "exam_statistics": "exams",
    "exam statistics": "exams",
    "crypto": "crypto",
    "crypto_market": "crypto",
    "crypto_market_daily": "crypto",
    "crypto market trends": "crypto",
}


def resolve_dataset_name(name: str) -> DatasetName:
    """Normalize a user-supplied dataset name or alias to a canonical `DatasetName`."""
    normalized = name.strip().lower().replace("-", "_")
    if normalized in DATASET_ALIASES:
        return DATASET_ALIASES[normalized]
    valid = ", ".join(DATASET_SPECS.keys())
    raise ValueError(f"Unknown dataset {name!r}. Expected one of: {valid}.")


def _bundled_csv_path(filename: str) -> Path:
    data_pkg = resources.files("dataset_hub").joinpath("data", filename)
    return Path(str(data_pkg))


def _read_csv(path: Path | None, spec: DatasetSpec) -> pd.DataFrame:
    target = path if path is not None else _bundled_csv_path(spec.filename)
    if not target.exists():
        raise FileNotFoundError(f"Dataset file not found: {target}")
    df = pd.read_csv(target)
    return validate_dataframe(df, spec.key)


def validate_dataframe(df: pd.DataFrame, dataset: DatasetName) -> pd.DataFrame:
    """Validate required columns, parse dates/numerics, and check domain invariants."""
    spec = DATASET_SPECS[dataset]
    missing = [col for col in spec.required_columns if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"Dataset '{dataset}' is missing required columns: {', '.join(missing)}"
        )
    if df.empty:
        raise DatasetValidationError(f"Dataset '{dataset}' must not be empty.")

    validated = df.copy()
    if spec.date_column is not None:
        validated[spec.date_column] = pd.to_datetime(validated[spec.date_column], errors="raise")

    if dataset == "fuel":
        numeric_cols = [
            "petrol_inr_per_l",
            "diesel_inr_per_l",
            "brent_crude_usd_bbl",
            "usdinr_rate",
            "base_price_petrol_inr",
            "base_price_diesel_inr",
            "central_excise_petrol_inr",
            "central_excise_diesel_inr",
            "state_vat_petrol_pct",
            "state_vat_diesel_pct",
            "dealer_commission_inr",
        ]
        for col in numeric_cols:
            validated[col] = pd.to_numeric(validated[col], errors="raise")
        if (validated["petrol_inr_per_l"] <= 0).any() or (validated["diesel_inr_per_l"] <= 0).any():
            raise DatasetValidationError("Fuel prices must be strictly positive.")
        validated = validated.sort_values(["date", "city"]).reset_index(drop=True)

    elif dataset == "exams":
        int_cols = ["year", "registered", "appeared", "passed"]
        float_cols = [
            "pass_pct",
            "median_score_pct",
            "female_share_pct",
            "male_share_pct",
            "female_pass_pct",
            "male_pass_pct",
        ]
        for col in int_cols:
            validated[col] = pd.to_numeric(validated[col], errors="raise").astype(int)
        for col in float_cols:
            validated[col] = pd.to_numeric(validated[col], errors="raise").astype(float)
        if (validated["appeared"] > validated["registered"]).any():
            raise DatasetValidationError("Exam appeared count cannot exceed registered count.")
        if (validated["passed"] > validated["appeared"]).any():
            raise DatasetValidationError("Exam passed count cannot exceed appeared count.")
        if ((validated["pass_pct"] < 0) | (validated["pass_pct"] > 100)).any():
            raise DatasetValidationError("Exam pass_pct must be between 0 and 100.")
        validated = validated.sort_values(["year", "exam_name", "state", "stream"]).reset_index(
            drop=True
        )

    elif dataset == "crypto":
        numeric_cols = [
            "open_usd",
            "high_usd",
            "low_usd",
            "close_usd",
            "volume_24h_usd",
            "market_cap_usd",
        ]
        for col in numeric_cols:
            validated[col] = pd.to_numeric(validated[col], errors="raise").astype(float)
        if (validated["low_usd"] > validated["high_usd"]).any():
            raise DatasetValidationError("Crypto low_usd cannot exceed high_usd.")
        if (validated["close_usd"] <= 0).any() or (validated["volume_24h_usd"] < 0).any():
            raise DatasetValidationError(
                "Crypto close_usd must be positive and volume non-negative."
            )
        validated = validated.sort_values(["date", "symbol"]).reset_index(drop=True)

    return validated


def load_fuel_prices(path: Path | None = None) -> pd.DataFrame:
    """Load and validate the bundled Indian metro fuel prices dataset."""
    return _read_csv(path, DATASET_SPECS["fuel"])


def load_exam_statistics(path: Path | None = None) -> pd.DataFrame:
    """Load and validate the bundled Indian competitive and board exam statistics dataset."""
    return _read_csv(path, DATASET_SPECS["exams"])


def load_crypto_market(path: Path | None = None) -> pd.DataFrame:
    """Load and validate the bundled daily crypto market OHLCV dataset."""
    return _read_csv(path, DATASET_SPECS["crypto"])


def load_dataset(name: str, path: Path | None = None) -> pd.DataFrame:
    """Load and validate any supported dataset by canonical name or alias."""
    canonical = resolve_dataset_name(name)
    if canonical == "fuel":
        return load_fuel_prices(path)
    if canonical == "exams":
        return load_exam_statistics(path)
    return load_crypto_market(path)


def filter_fuel_prices(
    df: pd.DataFrame,
    *,
    cities: Iterable[str] | None = None,
    states: Iterable[str] | None = None,
    start_date: date | pd.Timestamp | str | None = None,
    end_date: date | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Filter fuel prices by city, state, and inclusive date range."""
    out = df.copy()
    if cities is not None:
        city_set = {c for c in cities}
        if city_set:
            out = out[out["city"].isin(city_set)]
        else:
            return out.iloc[0:0]
    if states is not None:
        state_set = {s for s in states}
        if state_set:
            out = out[out["state"].isin(state_set)]
        else:
            return out.iloc[0:0]
    if start_date is not None:
        out = out[out["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        out = out[out["date"] <= pd.Timestamp(end_date)]
    return out.reset_index(drop=True)


def filter_exam_statistics(
    df: pd.DataFrame,
    *,
    exams: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
    states: Iterable[str] | None = None,
    streams: Iterable[str] | None = None,
    year_range: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """Filter exam statistics by exam name, category, state, stream, and year bounds."""
    out = df.copy()
    for col, values in (
        ("exam_name", exams),
        ("exam_category", categories),
        ("state", states),
        ("stream", streams),
    ):
        if values is not None:
            val_set = set(values)
            if val_set:
                out = out[out[col].isin(val_set)]
            else:
                return out.iloc[0:0]
    if year_range is not None:
        min_year, max_year = year_range
        out = out[(out["year"] >= min_year) & (out["year"] <= max_year)]
    return out.reset_index(drop=True)


def filter_crypto_market(
    df: pd.DataFrame,
    *,
    symbols: Iterable[str] | None = None,
    start_date: date | pd.Timestamp | str | None = None,
    end_date: date | pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Filter crypto market data by coin ticker symbol and inclusive date range."""
    out = df.copy()
    if symbols is not None:
        sym_set = {s.upper() for s in symbols}
        if sym_set:
            out = out[out["symbol"].str.upper().isin(sym_set)]
        else:
            return out.iloc[0:0]
    if start_date is not None:
        out = out[out["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        out = out[out["date"] <= pd.Timestamp(end_date)]
    return out.reset_index(drop=True)
