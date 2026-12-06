"""SSRF-safe CoinGecko live market snapshot fetcher with timeout and CSV cache fallback."""

from __future__ import annotations

import ipaddress
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import pandas as pd

from dataset_hub.services.datasets import load_crypto_market

ALLOWED_COINGECKO_HOST = "api.coingecko.com"
COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"
MAX_RESPONSE_BYTES = 1_048_576  # 1 MiB ceiling on API response size

COIN_ID_TO_SYMBOL: dict[str, str] = {
    "bitcoin": "BTC",
    "ethereum": "ETH",
    "solana": "SOL",
    "matic-network": "MATIC",
    "chainlink": "LINK",
}
SYMBOL_TO_COIN_ID: dict[str, str] = {v: k for k, v in COIN_ID_TO_SYMBOL.items()}


class UnsafeURLError(ValueError):
    """Raised when an external URL fails SSRF allowlist validation."""


@dataclass(frozen=True, slots=True)
class LiveCryptoResult:
    """Result container returned by live CoinGecko fetch or fallback."""

    data: pd.DataFrame
    source: Literal["coingecko_live", "cache", "bundled_fallback"]
    fetched_at: datetime
    warning: str | None = None


@dataclass(slots=True)
class _CacheEntry:
    data: pd.DataFrame
    fetched_at: datetime
    monotonic_ts: float


_LIVE_CACHE: dict[tuple[str, ...], _CacheEntry] = {}


def clear_live_crypto_cache() -> None:
    """Clear the in-memory live CoinGecko snapshot cache."""
    _LIVE_CACHE.clear()


def validate_safe_coingecko_url(url: str) -> str:
    """Validate that a URL strictly targets the HTTPS CoinGecko v3 API (SSRF guard)."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise UnsafeURLError(f"Only HTTPS URLs are permitted, got scheme {parsed.scheme!r}.")
    if parsed.username or parsed.password:
        raise UnsafeURLError("URLs with embedded credentials are not permitted.")
    if parsed.port not in (None, 443):
        raise UnsafeURLError(f"Non-standard port {parsed.port!r} is not permitted.")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise UnsafeURLError("Missing hostname in URL.")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise UnsafeURLError("Direct IP addresses are not permitted.")

    if hostname != ALLOWED_COINGECKO_HOST:
        raise UnsafeURLError(
            f"Host {hostname!r} is not allowlisted (expected {ALLOWED_COINGECKO_HOST!r})."
        )
    if not parsed.path.startswith("/api/v3/"):
        raise UnsafeURLError("Path must start with '/api/v3/'.")
    return url


def _bundled_latest_snapshot(symbols: tuple[str, ...]) -> pd.DataFrame:
    df = load_crypto_market()
    filtered = df[df["symbol"].isin(symbols)].copy()
    if filtered.empty:
        filtered = df.copy()
    latest_date = filtered["date"].max()
    snapshot = filtered[filtered["date"] == latest_date].copy()
    snapshot = snapshot.sort_values("market_cap_usd", ascending=False).reset_index(drop=True)
    snapshot["price_change_pct_24h"] = 0.0
    return snapshot[
        [
            "date",
            "symbol",
            "name",
            "close_usd",
            "high_usd",
            "low_usd",
            "volume_24h_usd",
            "market_cap_usd",
            "price_change_pct_24h",
        ]
    ]


def _parse_coingecko_payload(payload: Any, allowed_symbols: set[str]) -> pd.DataFrame:
    if not isinstance(payload, list) or not payload:
        raise ValueError("CoinGecko payload must be a non-empty JSON list.")

    records: list[dict[str, Any]] = []
    now_date = pd.Timestamp(datetime.now(UTC).date())
    for item in payload:
        if not isinstance(item, dict):
            continue
        coin_id = str(item.get("id", "")).lower()
        symbol = str(item.get("symbol", "")).upper()
        canonical_sym = COIN_ID_TO_SYMBOL.get(coin_id, symbol)
        if allowed_symbols and canonical_sym not in allowed_symbols:
            continue

        current_price = item.get("current_price")
        market_cap = item.get("market_cap")
        total_volume = item.get("total_volume")
        if current_price is None or market_cap is None or total_volume is None:
            raise ValueError(f"Incomplete market metrics for {canonical_sym}.")

        price_val = float(current_price)
        if price_val <= 0:
            raise ValueError(f"Non-positive current_price for {canonical_sym}.")

        high_24h = float(item.get("high_24h") or price_val)
        low_24h = float(item.get("low_24h") or price_val)
        pct_24h = float(item.get("price_change_percentage_24h") or 0.0)

        records.append(
            {
                "date": now_date,
                "symbol": canonical_sym,
                "name": str(item.get("name") or canonical_sym),
                "close_usd": price_val,
                "high_usd": max(high_24h, price_val),
                "low_usd": min(low_24h, price_val),
                "volume_24h_usd": float(total_volume),
                "market_cap_usd": float(market_cap),
                "price_change_pct_24h": round(pct_24h, 2),
            }
        )

    if not records:
        raise ValueError("No matching assets found in CoinGecko response.")
    return (
        pd.DataFrame(records).sort_values("market_cap_usd", ascending=False).reset_index(drop=True)
    )


def _prepare_request(
    symbols: list[str] | tuple[str, ...] | None,
    url: str,
) -> tuple[tuple[str, ...], dict[str, str], str]:
    safe_url = validate_safe_coingecko_url(url)
    target_symbols = tuple(
        dict.fromkeys((s.upper() for s in symbols) if symbols else COIN_ID_TO_SYMBOL.values())
    )
    coin_ids = [SYMBOL_TO_COIN_ID[s] for s in target_symbols if s in SYMBOL_TO_COIN_ID]
    if not coin_ids:
        coin_ids = list(COIN_ID_TO_SYMBOL.keys())
    params = {
        "vs_currency": "usd",
        "ids": ",".join(coin_ids),
        "order": "market_cap_desc",
        "sparkline": "false",
    }
    return target_symbols, params, safe_url


def _fallback_result(
    target_symbols: tuple[str, ...],
    reason: str,
    *,
    use_cache: bool,
) -> LiveCryptoResult:
    if use_cache and target_symbols in _LIVE_CACHE:
        cached = _LIVE_CACHE[target_symbols]
        return LiveCryptoResult(
            data=cached.data.copy(),
            source="cache",
            fetched_at=cached.fetched_at,
            warning=f"Live CoinGecko refresh failed ({reason}); serving cached live snapshot.",
        )
    return LiveCryptoResult(
        data=_bundled_latest_snapshot(target_symbols),
        source="bundled_fallback",
        fetched_at=datetime.now(UTC),
        warning=f"Live CoinGecko refresh unavailable ({reason}); serving bundled CSV snapshot.",
    )


def _decode_response(response: httpx.Response, target_symbols: tuple[str, ...]) -> pd.DataFrame:
    response.raise_for_status()
    if len(response.content) > MAX_RESPONSE_BYTES:
        raise ValueError("CoinGecko response exceeded 1 MiB safety limit.")
    payload = response.json()
    return _parse_coingecko_payload(payload, set(target_symbols))


def fetch_live_crypto_snapshot(
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    url: str = COINGECKO_MARKETS_URL,
    timeout_seconds: float = 10.0,
    cache_ttl_seconds: float = 300.0,
    use_cache: bool = True,
    force_refresh: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> LiveCryptoResult:
    """Fetch live CoinGecko market prices synchronously with SSRF guard and CSV fallback."""
    target_symbols, params, safe_url = _prepare_request(symbols, url)

    if use_cache and not force_refresh and target_symbols in _LIVE_CACHE:
        cached = _LIVE_CACHE[target_symbols]
        if (time.monotonic() - cached.monotonic_ts) <= cache_ttl_seconds:
            return LiveCryptoResult(
                data=cached.data.copy(),
                source="cache",
                fetched_at=cached.fetched_at,
            )

    timeout = httpx.Timeout(timeout_seconds, connect=min(5.0, timeout_seconds))
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            headers={"Accept": "application/json", "User-Agent": "india-data-streamlit-hub/0.1"},
        ) as client:
            response = client.get(safe_url, params=params)
        df = _decode_response(response, target_symbols)
    except (httpx.HTTPError, ValueError) as exc:
        return _fallback_result(target_symbols, str(exc), use_cache=use_cache)

    now = datetime.now(UTC)
    if use_cache:
        _LIVE_CACHE[target_symbols] = _CacheEntry(
            data=df.copy(),
            fetched_at=now,
            monotonic_ts=time.monotonic(),
        )
    return LiveCryptoResult(data=df, source="coingecko_live", fetched_at=now)


async def fetch_live_crypto_snapshot_async(
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
    url: str = COINGECKO_MARKETS_URL,
    timeout_seconds: float = 10.0,
    cache_ttl_seconds: float = 300.0,
    use_cache: bool = True,
    force_refresh: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
) -> LiveCryptoResult:
    """Fetch live CoinGecko market prices asynchronously with SSRF guard and CSV fallback."""
    target_symbols, params, safe_url = _prepare_request(symbols, url)

    if use_cache and not force_refresh and target_symbols in _LIVE_CACHE:
        cached = _LIVE_CACHE[target_symbols]
        if (time.monotonic() - cached.monotonic_ts) <= cache_ttl_seconds:
            return LiveCryptoResult(
                data=cached.data.copy(),
                source="cache",
                fetched_at=cached.fetched_at,
            )

    timeout = httpx.Timeout(timeout_seconds, connect=min(5.0, timeout_seconds))
    try:
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            transport=transport,
            headers={"Accept": "application/json", "User-Agent": "india-data-streamlit-hub/0.1"},
        ) as client:
            response = await client.get(safe_url, params=params)
        df = _decode_response(response, target_symbols)
    except (httpx.HTTPError, ValueError) as exc:
        return _fallback_result(target_symbols, str(exc), use_cache=use_cache)

    now = datetime.now(UTC)
    if use_cache:
        _LIVE_CACHE[target_symbols] = _CacheEntry(
            data=df.copy(),
            fetched_at=now,
            monotonic_ts=time.monotonic(),
        )
    return LiveCryptoResult(data=df, source="coingecko_live", fetched_at=now)
