"""Immutable elegos Event Contracts linking Ananke <-> Lathesis <-> Althea."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import pandas as pd


@dataclass(frozen=True)
class AllocationBudget:
    """Portfolio risk-budget snapshot emitted by Ananke on the 24h slow clock."""

    timestamp: Any
    symbols: tuple[str, ...]
    weights: dict[str, float]            # Base normalized weights (sum == 1.0)
    effective_budgets: dict[str, float]  # r_tot * weights[sym] (cap passed to Althea)
    r_tot: float                         # Global risk multiplier in [r_min, 1.0]
    q_mean: float                        # Directed contagion coverage q(t) in [0, 1]
    in_r1_regime: bool                   # True when q_mean > q_thresh
    vulnerability: dict[str, float]      # Diagnostic v_in = L_in^{-1} 1 per symbol

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = str(self.timestamp)
        d["symbols"] = list(self.symbols)
        return d


@dataclass(frozen=True)
class AdmissionDecision:
    """Entry-time authorization emitted by Ananke -> Althea upon receiving a Lathesis EntrySignal."""

    timestamp: Any
    symbol: str
    side: int                   # +1 (LONG) or -1 (SHORT)
    admitted: bool
    budget_cap: float           # Portfolio budget B_i(t) = r_tot * w_i (0.0 if rejected)
    r_tot: float
    q_mean: float
    cluster_heat_lhs: float     # exp(phi_i) diagnostic (1.0 if heat_cap disabled)
    reason: str                 # "ADMITTED", "REJECT_CLUSTER_HEAT", "UNKNOWN_SYMBOL", "FLAT_SIGNAL"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = str(self.timestamp)
        return d


@dataclass(frozen=True)
class ActivePosition:
    """Minimal open-position record tracked by Ananke for Eq. (1) cluster-heat accounting."""

    symbol: str
    side: int              # +1 or -1
    locked_weight: float   # Portfolio-level locked weight assigned at entry


@dataclass(frozen=True)
class TradeReceipt:
    """Closed-trade confirmation emitted by Althea -> Ananke upon position exit."""

    timestamp: Any
    symbol: str
    side: int
    entry_price: float
    exit_price: float
    locked_weight: float
    net_log_return: float
    reason: str = "ALTHEA_EXIT"


@dataclass
class AnankeBacktestResult:
    """Result bundle from coupled Lathesis v1.0 + Althea 4h + Ananke v1.0 portfolio validation."""

    symbols: tuple[str, ...]
    bar_returns: pd.Series
    gross_exposure: pd.Series
    q_series: pd.Series
    r_tot_series: pd.Series
    metrics: dict[str, float]
    yearly_returns_pct: dict[int, float]
    total_trades: int
    rejected_signals: int
    total_signals: int
