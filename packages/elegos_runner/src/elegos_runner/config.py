"""Immutable configuration for elegos-runner."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


DEFAULT_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "DOGEUSDT",
    "LINKUSDT",
)


@dataclass(frozen=True)
class RunnerConfig:
    """Configuration for ElegosOrchestrator."""

    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    macro_interval: str = "4h"
    warmup_bars: int = 240              # 40 days of 4h bars (satisfies Lathesis + Althea + Ananke)
    initial_equity: float = 10_000.0
    cost_bps: float = 10.0

    # Pillar presets / parameters
    althea_k_trail: float = 6.0
    althea_emergency_mult: float = 1.8
    althea_target_vol: float = 0.55
    althea_w_min: float = 0.35
    ananke_preset: str = "canonical_r1"  # "canonical_r1", "r1_with_heat_cap", "equal_weight"
    ananke_heat_cap: float | None = None

    # Public Binance market-data endpoint (no API keys required for paper-trading)
    base_url: str = "https://data-api.binance.vision/api/v3/klines"
    user_agent: str = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

    def __post_init__(self) -> None:
        if not self.symbols or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("symbols must be a non-empty tuple of unique strings")
        if self.warmup_bars < 185:
            raise ValueError("warmup_bars must be >= 185 to satisfy all 3 pillars")
        if self.initial_equity <= 0.0:
            raise ValueError("initial_equity must be positive")
        if self.cost_bps < 0.0:
            raise ValueError("cost_bps must be non-negative")
        if self.ananke_preset not in ("canonical_r1", "r1_with_heat_cap", "equal_weight"):
            raise ValueError(f"Unsupported ananke_preset: {self.ananke_preset!r}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["symbols"] = list(self.symbols)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RunnerConfig":
        dd = dict(d)
        dd["symbols"] = tuple(dd["symbols"])
        return cls(**dd)
