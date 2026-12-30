"""Strictly closed-candle 4h market data feed from Binance Vision public API."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
import time
import urllib.request
from typing import Sequence

import pandas as pd


@dataclass(frozen=True)
class OHLCVBar:
    """Single closed macro OHLCV bar."""

    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float


class BinanceVisionFeed:
    """Fetches strictly closed 4h OHLCV candles from Binance public market-data endpoint."""

    def __init__(
        self,
        base_url: str = "https://data-api.binance.vision/api/v3/klines",
        interval: str = "4h",
        user_agent: str = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)",
        timeout_sec: int = 20,
    ) -> None:
        self.base_url = base_url
        self.interval = interval
        self.user_agent = user_agent
        self.timeout_sec = timeout_sec

    @staticmethod
    def filter_closed_klines(raw_klines: list[list], now_ms: int | None = None) -> pd.DataFrame:
        """Convert raw Binance kline arrays to DataFrame, strictly dropping unclosed candles."""
        now = int(time.time() * 1000) if now_ms is None else int(now_ms)
        closed = [row for row in raw_klines if int(row[6]) < now]
        if not closed:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df = pd.DataFrame(
            closed,
            columns=[
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "quote_vol", "trades", "tb_base", "tb_quote", "ignore",
            ],
        )
        df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        for col in ("open", "high", "low", "close", "volume"):
            df[col] = df[col].astype(float)
        df = df.set_index("timestamp").sort_index()
        df = df[~df.index.duplicated(keep="first")]
        return df[["open", "high", "low", "close", "volume"]]

    def fetch_closed_klines(self, symbol: str, limit: int = 300, now_ms: int | None = None) -> pd.DataFrame:
        """Fetch up to `limit` most recent strictly closed candles for `symbol`."""
        req_limit = min(int(limit) + 2, 1000)  # Request +2 extra to absorb in-progress bar
        url = f"{self.base_url}?symbol={symbol}&interval={self.interval}&limit={req_limit}"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            data = json.loads(raw.decode("utf-8"))
        df = self.filter_closed_klines(data, now_ms=now_ms)
        return df.iloc[-limit:] if len(df) > limit else df

    def fetch_aligned_panel(
        self, symbols: Sequence[str], limit: int = 300, now_ms: int | None = None
    ) -> dict[str, pd.DataFrame]:
        """Fetch and inner-align closed candles across all symbols in the universe."""
        raw_map = {s: self.fetch_closed_klines(s, limit=limit, now_ms=now_ms) for s in symbols}
        common = None
        for df in raw_map.values():
            common = df.index if common is None else common.intersection(df.index)
        if common is None or len(common) == 0:
            raise RuntimeError("No overlapping closed candles found across universe")
        common = common.sort_values()
        return {s: df.loc[common].copy() for s, df in raw_map.items()}
