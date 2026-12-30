"""Validated immutable configuration and empirically proven presets for Ananke v1.0."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AnankeConfig:
    """Configuration for AnankeAllocator (Equal-Weight + R1 Systemic Phase Brake).

    All lookbacks are expressed in macro bars (default: 4h bars, 6 bars/day, 2,190 bars/year):
      - graph_window_bars = 180 -> 30-day strictly causal return window for B(t)
      - update_every_bars = 6   -> 24h slow clock (6x slower than 4h Lathesis/Althea)
      - q_thresh = 0.50         -> Theoretical R1 non-self-averaging phase boundary
      - q_ceil = 0.65           -> Full systemic brake saturation level
      - r_min = 0.50            -> Minimum global risk budget multiplier in deep R1
      - heat_cap = None         -> Optional EJP Eq. (1) cluster heat gate (disabled by default)
    """

    macro_rule: str = "4h"
    macro_bars_per_year: int = 365 * 6  # 2,190 4h bars/year

    # Slow-clock directed contagion graph parameters
    graph_window_bars: int = 180  # 30 days on 4h bars
    update_every_bars: int = 6    # 24h slow clock

    # R1 Phase Brake (Theorem 3 & 4 non-self-averaging boundary q > 0.50)
    use_r1_brake: bool = True
    q_thresh: float = 0.50
    q_ceil: float = 0.65
    r_min: float = 0.50

    # Optional EJP Eq. (1) Cluster Heat Admission Gate (disabled by default)
    heat_cap: float | None = None

    def __post_init__(self) -> None:
        if self.macro_bars_per_year <= 0:
            raise ValueError("macro_bars_per_year must be positive")
        if self.graph_window_bars < 10:
            raise ValueError("graph_window_bars must be >= 10")
        if self.update_every_bars < 1:
            raise ValueError("update_every_bars must be >= 1")
        if not (0.0 <= self.q_thresh < self.q_ceil <= 1.0):
            raise ValueError("Must satisfy 0.0 <= q_thresh < q_ceil <= 1.0")
        if not (0.0 < self.r_min <= 1.0):
            raise ValueError("r_min must be in (0.0, 1.0]")
        if self.heat_cap is not None and self.heat_cap <= 1.0:
            raise ValueError("heat_cap must be None or > 1.0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def canonical_r1(cls) -> "AnankeConfig":
        """Canonical v1.0 preset: Equal-Weight + R1 Phase Brake (q>0.50, r_min=0.50, 24h clock)."""
        return cls(
            use_r1_brake=True,
            q_thresh=0.50,
            q_ceil=0.65,
            r_min=0.50,
            heat_cap=None,
        )

    @classmethod
    def r1_with_heat_cap(cls, heat_cap: float = 4.0) -> "AnankeConfig":
        """Advanced tail-defense preset for n>=8 universes: R1 Phase Brake + EJP Eq. (1) gate."""
        return cls(
            use_r1_brake=True,
            q_thresh=0.50,
            q_ceil=0.65,
            r_min=0.50,
            heat_cap=heat_cap,
        )

    @classmethod
    def equal_weight(cls) -> "AnankeConfig":
        """Unconstrained 1/n Equal-Weight baseline (for ablation benchmarking)."""
        return cls(
            use_r1_brake=False,
            heat_cap=None,
        )
