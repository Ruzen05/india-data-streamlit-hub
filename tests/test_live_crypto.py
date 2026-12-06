"""Tests for CoinGecko live market snapshot fetcher, SSRF guard, and fallback caching."""

from __future__ import annotations

import httpx
import pytest

from dataset_hub.services.live_crypto import (
    UnsafeURLError,
    clear_live_crypto_cache,
    fetch_live_crypto_snapshot,
    fetch_live_crypto_snapshot_async,
    validate_safe_coingecko_url,
)


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    clear_live_crypto_cache()


def _sample_coingecko_payload() -> list[dict[str, object]]:
    return [
        {
            "id": "bitcoin",
            "symbol": "btc",
            "name": "Bitcoin",
            "current_price": 98500.5,
            "market_cap": 1_950_000_000_000.0,
            "total_volume": 42_000_000_000.0,
            "high_24h": 99400.0,
            "low_24h": 97100.0,
            "price_change_percentage_24h": 2.34,
        },
        {
            "id": "ethereum",
            "symbol": "eth",
            "name": "Ethereum",
            "current_price": 3680.25,
            "market_cap": 442_000_000_000.0,
            "total_volume": 19_500_000_000.0,
            "high_24h": 3740.0,
            "low_24h": 3590.0,
            "price_change_percentage_24h": 1.85,
        },
    ]


def test_ssrf_url_validation() -> None:
    valid = "https://api.coingecko.com/api/v3/coins/markets"
    assert validate_safe_coingecko_url(valid) == valid

    unsafe_urls = [
        "http://api.coingecko.com/api/v3/coins/markets",
        "https://localhost/api/v3/coins/markets",
        "https://127.0.0.1/api/v3/coins/markets",
        "https://169.254.169.254/latest/meta-data/",
        "https://evil.example.com/api/v3/coins/markets",
        "https://user:pass@api.coingecko.com/api/v3/coins/markets",
        "https://api.coingecko.com:8443/api/v3/coins/markets",
        "https://api.coingecko.com/admin/secret",
    ]
    for bad in unsafe_urls:
        with pytest.raises(UnsafeURLError):
            validate_safe_coingecko_url(bad)


def test_live_crypto_sync_mock_and_cache() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.url.host == "api.coingecko.com"
        return httpx.Response(200, json=_sample_coingecko_payload())

    transport = httpx.MockTransport(handler)
    res1 = fetch_live_crypto_snapshot(symbols=["BTC", "ETH"], transport=transport)

    assert res1.source == "coingecko_live"
    assert res1.warning is None
    assert len(res1.data) == 2
    assert set(res1.data["symbol"]) == {"BTC", "ETH"}
    assert res1.data.loc[res1.data["symbol"] == "BTC", "close_usd"].iloc[0] == 98500.5
    assert call_count == 1

    # Second call should be served from in-memory TTL cache without hitting transport
    res2 = fetch_live_crypto_snapshot(symbols=["BTC", "ETH"], transport=transport)
    assert res2.source == "cache"
    assert call_count == 1


def test_live_crypto_falls_back_to_bundled_csv_on_http_error_or_timeout() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "rate limit"})

    res = fetch_live_crypto_snapshot(
        symbols=["BTC", "SOL"],
        transport=httpx.MockTransport(failing_handler),
        use_cache=False,
    )
    assert res.source == "bundled_fallback"
    assert res.warning is not None and "503" in res.warning
    assert set(res.data["symbol"]) == {"BTC", "SOL"}
    assert len(res.data) == 2

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    res_timeout = fetch_live_crypto_snapshot(
        symbols=["BTC"],
        transport=httpx.MockTransport(timeout_handler),
        use_cache=False,
    )
    assert res_timeout.source == "bundled_fallback"
    assert res_timeout.warning is not None and "timed out" in res_timeout.warning


def test_live_crypto_falls_back_to_stale_cache_when_refresh_fails() -> None:
    ok_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_sample_coingecko_payload())
    )
    res_ok = fetch_live_crypto_snapshot(symbols=["BTC", "ETH"], transport=ok_transport)
    assert res_ok.source == "coingecko_live"

    bad_transport = httpx.MockTransport(lambda request: httpx.Response(500))
    res_fallback = fetch_live_crypto_snapshot(
        symbols=["BTC", "ETH"],
        transport=bad_transport,
        force_refresh=True,
    )
    assert res_fallback.source == "cache"
    assert (
        res_fallback.warning is not None and "serving cached live snapshot" in res_fallback.warning
    )
    assert len(res_fallback.data) == 2


async def test_live_crypto_async_mock_and_invalid_payload_fallback() -> None:
    async_transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json=_sample_coingecko_payload())
    )
    res = await fetch_live_crypto_snapshot_async(
        symbols=["BTC", "ETH"],
        transport=async_transport,
    )
    assert res.source == "coingecko_live"
    assert len(res.data) == 2

    clear_live_crypto_cache()
    bad_json_transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"bad": 1}))
    res_bad = await fetch_live_crypto_snapshot_async(
        symbols=["BTC"],
        transport=bad_json_transport,
        use_cache=False,
    )
    assert res_bad.source == "bundled_fallback"
    assert res_bad.warning is not None
    assert len(res_bad.data) == 1
