"""Immutable elegos Event Contracts emitted by Lathesis."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import pandas as pd


@dataclass(frozen=True)
class EntrySignal:
    """Canonical Lathesis -> Althea handover event emitted at macro bar close."""

    timestamp: Any
    symbol: str
    side: int  # +1 (LONG), -1 (SHORT), 0 (NO_SIGNAL)
    entry_type: str
    price: float
    sigma_macro: float
    ann_vol: float
    z_drift_30d: float
    channel_level: float
    recommended_althea_k: float
    reason: str

    @property
    def is_actionable(self) -> bool:
        return self.side != 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = str(self.timestamp)
        return d


@dataclass
class LathesisBacktestResult:
    """Result bundle from coupled Lathesis + Althea historical validation."""

    symbol: str
    trades: pd.DataFrame
    bar_returns: pd.Series
    metrics: dict[str, float]
    yearly_returns_pct: dict[int, float]
    avg_hold_days: float
    trades_per_year: float
