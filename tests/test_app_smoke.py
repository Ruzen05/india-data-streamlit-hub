"""Smoke tests for `dataset_hub.app` helpers and Typer CLI commands."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from dataset_hub import app as app_module
from dataset_hub.cli import app as cli_app
from dataset_hub.services.datasets import load_crypto_market, load_exam_statistics, load_fuel_prices
from dataset_hub.services.live_crypto import LiveCryptoResult

runner = CliRunner(env={"NO_COLOR": "1", "TERM": "dumb"})
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return ANSI_ESCAPE_RE.sub("", text)


def test_app_helpers_smoke() -> None:
    assert set(app_module.DATASET_OPTIONS.values()) == {"fuel", "exams", "crypto"}
    assert app_module.format_delta(2.5, "%") == "+2.50%"
    assert app_module.format_delta(None) is None

    fuel_df = load_fuel_prices().head(20)
    csv_bytes = app_module.dataframe_to_csv_bytes(fuel_df)
    assert b"petrol_inr_per_l" in csv_bytes

    for key, df in (
        ("fuel", load_fuel_prices()),
        ("exams", load_exam_statistics()),
        ("crypto", load_crypto_market()),
    ):
        bullets = app_module.build_insights_bullets(key, df)  # type: ignore[arg-type]
        assert len(bullets) >= 4

    crypto_df = load_crypto_market()
    next_day = crypto_df["date"].max() + pd.Timedelta(days=1)
    live_df = pd.DataFrame(
        [
            {
                "date": next_day,
                "symbol": "BTC",
                "name": "Bitcoin",
                "close_usd": 100000.0,
                "high_usd": 101000.0,
                "low_usd": 99000.0,
                "volume_24h_usd": 50_000_000_000.0,
                "market_cap_usd": 1_980_000_000_000.0,
                "price_change_pct_24h": 1.5,
            }
        ]
    )
    merged = app_module.merge_live_crypto_snapshot(
        crypto_df,
        LiveCryptoResult(data=live_df, source="coingecko_live", fetched_at=datetime.now(UTC)),
    )
    assert len(merged) == len(crypto_df) + 1
    assert merged["date"].max() == next_day


def test_cli_help_and_version() -> None:
    res_help = runner.invoke(cli_app, ["--help"])
    assert res_help.exit_code == 0
    help_out = _plain(res_help.stdout)
    assert "run" in help_out
    assert "summary" in help_out
    assert "export" in help_out

    res_run_help = runner.invoke(cli_app, ["run", "--help"])
    assert res_run_help.exit_code == 0
    assert "--port" in _plain(res_run_help.stdout)

    res_ver = runner.invoke(cli_app, ["version"])
    assert res_ver.exit_code == 0
    assert "dataset-hub" in _plain(res_ver.stdout)


def test_cli_summary_all_datasets() -> None:
    for name in ("fuel", "exams", "crypto"):
        res = runner.invoke(cli_app, ["summary", name])
        assert res.exit_code == 0
        assert "Dataset Overview" in res.stdout
        assert "Key Performance Indicators" in res.stdout

    res_bad = runner.invoke(cli_app, ["summary", "invalid_dataset"])
    assert res_bad.exit_code == 2


def test_cli_export_csv_and_json(tmp_path: Path) -> None:
    csv_out = tmp_path / "nested" / "delhi_fuel.csv"
    res_csv = runner.invoke(
        cli_app,
        ["export", "fuel", "--city", "Delhi", "--out", str(csv_out)],
    )
    assert res_csv.exit_code == 0
    assert csv_out.exists()
    exported_df = pd.read_csv(csv_out)
    assert len(exported_df) == 60
    assert set(exported_df["city"]) == {"Delhi"}

    json_out = tmp_path / "btc.json"
    res_json = runner.invoke(
        cli_app,
        ["export", "crypto", "--symbol", "BTC", "--format", "json", "--out", str(json_out)],
    )
    assert res_json.exit_code == 0
    assert json_out.exists()
    parsed = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(parsed) == 365
    assert parsed[0]["symbol"] == "BTC"
