"""Validated immutable configuration and empirically proven presets for Lathesis v1.0."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class LathesisConfig:
    """Configuration for LathesisModel (Asymmetric Macro-Wave Structural Escape Engine).

    All lookbacks are expressed in macro bars (default: 4h bars, 6 bars/day, 2,190 bars/year).
      - donchian_bars = 120  -> 20-day structural high/low escape channel
      - macro_ema_bars = 240 -> 40-day macro trend regime divider
      - drift_bars = 180     -> 30-day volatility-normalized drift window
      - sigma_bars = 180     -> 30-day baseline realized macro sigma (for Althea handover)
      - vol_span_bars = 84   -> 14-day EWMA volatility span (for Entry-Time VT & z_drift)
    """

    macro_rule: str = "4h"
    macro_bars_per_year: int = 365 * 6  # 2,190 4h bars/year (24/7 crypto)

    # Structural Escape (First-Passage Ignition)
    donchian_bars: int = 120  # 20 days on 4h bars

    # Asymmetric Macro Regime Gate
    direction_mode: str = "asym"  # "asym", "long_only", "sym"
    macro_ema_bars: int = 240     # 40 days on 4h bars
    drift_bars: int = 180         # 30 days on 4h bars
    short_z_max: float = -0.50    # Short allowed only if C < EMA_macro AND z_30d < -0.50
    long_z_min: float = -1.00     # Long vetoed only in deep bear (C < EMA_macro AND z_30d < -1.00)

    # Volatility Estimators (strictly causal)
    sigma_bars: int = 180         # 30-day baseline sigma_macro
    vol_span_bars: int = 84       # 14-day EWMA fast vol

    # Handover Contract Recommendation for Althea
    recommended_althea_k: float = 6.0  # 6.0 * sigma_4h (~2.5s daily); 7.5 for slower waves
    entry_type: str = "macro_wave"

    def __post_init__(self) -> None:
        if self.macro_bars_per_year <= 0:
            raise ValueError("macro_bars_per_year must be positive")
        if self.donchian_bars < 5:
            raise ValueError("donchian_bars must be >= 5")
        if self.macro_ema_bars < 10:
            raise ValueError("macro_ema_bars must be >= 10")
        if self.drift_bars < 10:
            raise ValueError("drift_bars must be >= 10")
        if self.sigma_bars < 10:
            raise ValueError("sigma_bars must be >= 10")
        if self.vol_span_bars < 5:
            raise ValueError("vol_span_bars must be >= 5")
        if self.direction_mode not in ("asym", "long_only", "sym"):
            raise ValueError(f"Unsupported direction_mode: {self.direction_mode!r}")
        if self.recommended_althea_k <= 0:
            raise ValueError("recommended_althea_k must be positive")

    @property
    def warmup_bars(self) -> int:
        """Minimum macro bars required before emitting live signals."""
        return max(self.donchian_bars + 1, self.drift_bars + 1, self.sigma_bars)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def macro_wave(cls, recommended_althea_k: float = 6.0) -> "LathesisConfig":
        """Canonical preset: 20-day 4h asymmetric escape (proven positive across 6Y & 8 coins)."""
        return cls(
            donchian_bars=120,
            direction_mode="asym",
            recommended_althea_k=recommended_althea_k,
        )

    @classmethod
    def macro_wave_slow(cls) -> "LathesisConfig":
        """Slower trend-harvesting preset paired with Althea k=7.5 (AvgHold ~13.6d)."""
        return cls(
            donchian_bars=120,
            direction_mode="asym",
            recommended_althea_k=7.5,
        )

    @classmethod
    def macro_wave_fast(cls) -> "LathesisConfig":
        """Faster swing preset paired with Althea k=4.5 (AvgHold ~5.8d, higher 5-coin blind Sharpe)."""
        return cls(
            donchian_bars=120,
            direction_mode="asym",
            recommended_althea_k=4.5,
        )

    @classmethod
    def long_only(cls, recommended_althea_k: float = 6.0) -> "LathesisConfig":
        """Spot long-only preset (zero short exposure; Althea moves to cash in bear regimes)."""
        return cls(
            donchian_bars=120,
            direction_mode="long_only",
            recommended_althea_k=recommended_althea_k,
        )

    @classmethod
    def symmetric(cls, recommended_althea_k: float = 6.0) -> "LathesisConfig":
        """Symmetric Long/Short baseline preset (for ablation benchmarking)."""
        return cls(
            donchian_bars=120,
            direction_mode="sym",
            recommended_althea_k=recommended_althea_k,
        )
