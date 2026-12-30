"""Althea — Unified Production Exit, Regime-Monitoring & Volatility-Targeting Model.

Distills all empirically verified components into a single cohesive model:
  1. Calm Macro Close-Trail (1h, k_trail=3.0 sigma) + 5m Black-Swan Circuit Breaker (5.0 sigma)
  2. Dual-Mode Presets:
       - AltheaConfig.early_entry(): Static 3.0s Close-Trail + Entry-Time Vol Targeting
       - AltheaConfig.late_entry():  3.0s Trail + Profit-Ratchet + Directional CUSUM + ClimaxW2
                                     + Anti-Chase Stretch Veto (<= 2.0s) + Entry-Time Vol Targeting
       - AltheaConfig.altcoin_momentum(): Same as late_entry with max_entry_stretch=None
  3. Live Bar-by-Bar API (.fit, .on_macro_bar, .on_micro_bar, .checkpoint, .restore)
     AND strictly causal historical .backtest(df_5m) engine.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Callable
import math
import numpy as np
import pandas as pd

from althea.backtest import calibrate_cusum, compute_metrics, ma_crossover_signals
from althea.config import ERIConfig
from althea.engine import ERIEngine, TradeState


@dataclass(frozen=True)
class AltheaConfig:
    """Configuration for AltheaModel."""
    macro_rule: str = "1h"
    macro_bars_per_year: int = 365 * 24
    cost_bps: float = 10.0

    # Exit Geometry
    k_trail: float = 3.0
    k_emergency: float | None = 5.0
    use_ratchet: bool = True
    ratchet_start_s: float = 3.0
    ratchet_slope: float = 0.25
    k_min: float = 1.2

    # Non-Sticky ClimaxW2 (blow-off top protection)
    use_climax_w2: bool = True
    climax_start_s: float = 3.5
    climax_range_s: float = 1.7
    climax_vol_ratio: float = 3.0
    k_climax: float = 1.0
    climax_window_bars: int = 2

    # Regime Gate & Entry Hygiene
    use_cusum_veto: bool = True
    use_dir_cusum: bool = True
    er_window: int = 24
    er_thresh: float = 0.35
    max_entry_stretch: float | None = 2.0
    fast_ma: int = 12
    slow_ma: int = 48

    # Entry-Time Volatility Targeting (strictly locked at entry; never rebalanced mid-trade)
    target_vol: float | None = 0.35
    vol_span_bars: int = 72
    w_min: float = 0.20
    w_max: float = 1.0

    @classmethod
    def early_entry(cls, target_vol: float | None = 0.35, cost_bps: float = 10.0) -> "AltheaConfig":
        """Preset for early-trend / high-quality alpha signals (Static 3.0s trail, no ratchet choking)."""
        return cls(
            cost_bps=cost_bps,
            k_trail=3.0,
            use_ratchet=False,
            use_climax_w2=False,
            max_entry_stretch=None,
            target_vol=target_vol,
        )

    @classmethod
    def late_entry(cls, target_vol: float | None = 0.35, cost_bps: float = 10.0) -> "AltheaConfig":
        """Preset for lagging crossover signals on BTC/ETH majors (Ratchet + ClimaxW2 + Stretch<=2.0s + VT)."""
        return cls(
            cost_bps=cost_bps,
            k_trail=3.0,
            use_ratchet=True,
            use_climax_w2=True,
            max_entry_stretch=2.0,
            target_vol=target_vol,
        )

    @classmethod
    def altcoin_momentum(cls, target_vol: float | None = 0.35, cost_bps: float = 10.0) -> "AltheaConfig":
        """Preset for high-beta parabolic altcoins (e.g. SOL, AnnVol > 58%): disables Stretch Veto."""
        return cls(
            cost_bps=cost_bps,
            k_trail=3.0,
            use_ratchet=True,
            use_climax_w2=True,
            max_entry_stretch=None,
            target_vol=target_vol,
        )

    @classmethod
    def macro_wave(
        cls,
        k_trail: float = 6.0,
        emergency_mult: float = 1.8,
        target_vol: float | None = 0.55,
        w_min: float = 0.35,
        w_max: float = 1.00,
        cost_bps: float = 10.0,
    ) -> "AltheaConfig":
        """Canonical 4h preset paired with Lathesis v1.0 macro_wave() and Ananke v1.0 canonical_r1().

        Disables 1h-era PageCUSUM entry-veto (Lathesis 4h already enforces 30d/40d macro trend gates)
        and raises Spot VT utilization to target_vol=0.55 (w_min=0.35, w_max=1.00).
        """
        return cls(
            macro_rule="4h",
            macro_bars_per_year=365 * 6,
            cost_bps=cost_bps,
            k_trail=k_trail,
            k_emergency=k_trail * emergency_mult,
            use_ratchet=False,
            use_climax_w2=False,
            use_cusum_veto=False,
            use_dir_cusum=False,
            max_entry_stretch=None,
            target_vol=target_vol,
            vol_span_bars=84,
            w_min=w_min,
            w_max=w_max,
        )


@dataclass
class AltheaDecision:
    action: str  # "HOLD", "ENTER_LONG", "ENTER_SHORT", "EXIT", "VETO", "FLAT"
    direction: int
    weight: float
    k_eff: float
    reason: str
    unrealized_log_ret: float
    peak_log_ret: float
    cusum_halt: bool
    climax_ttl: int
    ann_vol: float
    stretch_sigma: float


@dataclass
class AltheaBacktestResult:
    trades: pd.DataFrame
    metrics: dict[str, float]
    exit_reasons: dict[str, int]
    sigma_macro: float
    avg_peak_tax_bps: float
    dir_cusum_overrides: int
    stretch_vetoes: int
    climax_triggers: int
    avg_position_weight: float


def resample_ohlcv(df_5m: pd.DataFrame, rule: str = "1h") -> pd.DataFrame:
    """Resample 5m OHLC(V) DataFrame to macro timeframe."""
    agg_map = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df_5m.columns:
        agg_map["volume"] = "sum"
    return df_5m.resample(rule).agg(agg_map).dropna()


class AltheaModel:
    """Unified streaming and backtesting model for Althea."""

    def __init__(self, config: AltheaConfig | None = None) -> None:
        self.cfg = config or AltheaConfig.late_entry()
        self.sigma_macro: float = 0.005
        self.engine: ERIEngine | None = None
        self._dummy_trade = TradeState()
        self._fitted: bool = False

        # Live rolling buffers (strictly causal)
        self._closes: deque[float] = deque(maxlen=max(self.cfg.slow_ma, self.cfg.er_window) + 2)
        self._vols: deque[float] = deque(maxlen=25)
        self._ewma_var: float | None = None
        self._prev_macro_close: float | None = None
        self._prev_micro_close: float | None = None

        # Active position state
        self.q: int = 0
        self.weight: float = 1.0
        self.pi: float = 0.0
        self.peak_pi: float = 0.0
        self.climax_ttl: int = 0
        self.bars_held: int = 0
        self.trade_sigma: float = 0.0
        self.entry_px: float = 0.0

    def _active_sigma(self) -> float:
        """Return entry-locked trade_sigma if set, else baseline calibrated sigma_macro."""
        return self.trade_sigma if self.trade_sigma > 0.0 else self.sigma_macro

    def _k_effective(self, peak_ret: float) -> float:
        if not self.cfg.use_ratchet:
            return self.cfg.k_trail
        m_sig = peak_ret / max(self._active_sigma(), 1e-9)
        if m_sig > self.cfg.ratchet_start_s:
            return max(
                self.cfg.k_min,
                self.cfg.k_trail - self.cfg.ratchet_slope * (m_sig - self.cfg.ratchet_start_s),
            )
        return self.cfg.k_trail

    def _current_ann_vol(self) -> float:
        var = self._ewma_var if self._ewma_var is not None else (self.sigma_macro ** 2)
        return math.sqrt(max(var, 1e-12) * self.cfg.macro_bars_per_year)

    def _compute_weight(self, ann_vol: float) -> float:
        if self.cfg.target_vol is None:
            return 1.0
        return float(np.clip(self.cfg.target_vol / max(ann_vol, 1e-6), self.cfg.w_min, self.cfg.w_max))

    def fit(self, df_macro_train: pd.DataFrame) -> "AltheaModel":
        """Strictly causal calibration of baseline sigma, V_bar, EWMA vol, and Page's CUSUM."""
        if len(df_macro_train) < max(30, self.cfg.er_window + 2):
            raise ValueError("df_macro_train must have at least 30 macro bars")

        r_tr = np.log(df_macro_train["close"].astype(float)).diff().dropna()
        v_cc = float(np.mean(r_tr.to_numpy() ** 2) * self.cfg.macro_bars_per_year)
        self.sigma_macro = math.sqrt(max(v_cc, 1e-10) / self.cfg.macro_bars_per_year)

        eri_cfg = ERIConfig(
            bars_per_year=self.cfg.macro_bars_per_year,
            Theta_H=12.0 / self.cfg.macro_bars_per_year,
            q01=0.005 * self.cfg.macro_bars_per_year,
            q10=0.005 * self.cfg.macro_bars_per_year,
            cost_bps=self.cfg.cost_bps,
            V_bar=v_cc,
            b_bar=math.log(max(v_cc, 1e-6)),
        )
        self.engine = ERIEngine(eri_cfg)
        calibrate_cusum(self.engine, df_macro_train)

        # Warm up causal rolling buffers from training tail
        self._closes.clear()
        self._vols.clear()
        for c_val in df_macro_train["close"].astype(float).iloc[-self._closes.maxlen :]:
            self._closes.append(float(c_val))
        if "volume" in df_macro_train.columns:
            for v_val in df_macro_train["volume"].astype(float).iloc[-25:]:
                self._vols.append(float(v_val))
        alpha = 2.0 / (max(self.cfg.vol_span_bars, 2) + 1.0)
        ew_v = self.sigma_macro ** 2
        for rv in r_tr.to_numpy():
            ew_v = (1.0 - alpha) * ew_v + alpha * float(rv * rv)
        self._ewma_var = ew_v
        self._prev_macro_close = float(df_macro_train["close"].iloc[-1])
        self._prev_micro_close = self._prev_macro_close
        self._fitted = True
        return self

    def on_micro_bar(
        self,
        close_5m: float,
        micro_emergency_fn: Callable[[int, float], bool] | None = None,
    ) -> AltheaDecision:
        """Process a 5-minute bar strictly for Black-Swan Emergency Circuit Breaker monitoring."""
        if not self._fitted:
            raise RuntimeError("Call AltheaModel.fit(df_macro_train) before live stepping.")
        c_now = float(close_5m)
        c_prev = self._prev_micro_close if self._prev_micro_close is not None else c_now
        self._prev_micro_close = c_now

        if self.q == 0:
            return AltheaDecision(
                action="FLAT", direction=0, weight=0.0, k_eff=self.cfg.k_trail,
                reason="flat", unrealized_log_ret=0.0, peak_log_ret=0.0,
                cusum_halt=False, climax_ttl=0, ann_vol=self._current_ann_vol(), stretch_sigma=0.0,
            )

        lr = math.log(max(c_now, 1e-12) / max(c_prev, 1e-12))
        self.pi += self.q * lr
        dd = self.peak_pi - self.pi
        hit = (
            self.cfg.k_emergency is not None and dd >= self.cfg.k_emergency * self._active_sigma()
        ) or (micro_emergency_fn is not None and micro_emergency_fn(self.q, dd))

        if hit:
            d_out = AltheaDecision(
                action="EXIT", direction=self.q, weight=self.weight,
                k_eff=self.cfg.k_emergency or self.cfg.k_trail, reason="micro_emergency",
                unrealized_log_ret=self.pi, peak_log_ret=self.peak_pi,
                cusum_halt=False, climax_ttl=0, ann_vol=self._current_ann_vol(), stretch_sigma=0.0,
            )
            self._reset_position()
            return d_out

        return AltheaDecision(
            action="HOLD", direction=self.q, weight=self.weight,
            k_eff=self._k_effective(self.peak_pi), reason="micro_hold",
            unrealized_log_ret=self.pi, peak_log_ret=self.peak_pi,
            cusum_halt=False, climax_ttl=self.climax_ttl, ann_vol=self._current_ann_vol(), stretch_sigma=0.0,
        )

    def on_macro_bar(
        self,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float | None = None,
        entry_signal: int = 0,
        micro_already_updated: bool = False,
        entry_sigma_macro: float | None = None,
    ) -> AltheaDecision:
        """Process a closed macro bar (default 1h) and return a strictly causal trading decision."""
        if not self._fitted or self.engine is None:
            raise RuntimeError("Call AltheaModel.fit(df_macro_train) before live stepping.")

        c_prev = self._prev_macro_close if self._prev_macro_close is not None else float(open_px)
        lr = math.log(max(close_px, 1e-12) / max(c_prev, 1e-12))

        # Prior 24-bar median volume (strictly excluding current bar)
        vol_med = float(np.median(list(self._vols))) if len(self._vols) >= 5 else 1.0

        # Update causal regime filter (position-invariant q=0)
        out = self.engine.step(
            float(open_px), float(high_px), float(low_px), float(close_px), float(c_prev),
            self._dummy_trade, q_override=0,
        )

        # Update causal EWMA volatility & rolling buffers
        alpha = 2.0 / (max(self.cfg.vol_span_bars, 2) + 1.0)
        prev_var = self._ewma_var if self._ewma_var is not None else (self.sigma_macro ** 2)
        self._ewma_var = (1.0 - alpha) * prev_var + alpha * (lr * lr)
        ann_vol = self._current_ann_vol()

        self._closes.append(float(close_px))
        if volume is not None:
            self._vols.append(float(volume))
        self._prev_macro_close = float(close_px)
        if not micro_already_updated:
            self._prev_micro_close = float(close_px)

        # Kaufman Efficiency Ratio over er_window
        er = 0.0
        net_move = 0.0
        if len(self._closes) > self.cfg.er_window:
            arr = np.array(list(self._closes)[-(self.cfg.er_window + 1) :], dtype=float)
            net_move = math.log(arr[-1] / arr[0])
            path_len = float(np.sum(np.abs(np.diff(np.log(arr)))))
            er = abs(net_move) / max(path_len, 1e-12)

        # Stretch vs slow_ma
        ma_slow = float(np.mean(list(self._closes)[-self.cfg.slow_ma :]))
        stretch_raw = math.log(max(close_px, 1e-12) / max(ma_slow, 1e-12)) / max(self.sigma_macro, 1e-9)

        # Active position management
        if self.q != 0:
            active_sig = self._active_sigma()
            if not micro_already_updated:
                self.pi += self.q * lr
            self.peak_pi = max(self.peak_pi, self.pi)
            self.bars_held += 1

            # Intrabar worst-wick emergency breaker when running macro-only (without 5m feed)
            if (not micro_already_updated) and self.cfg.k_emergency is not None and self.entry_px > 0.0:
                worst_px = float(low_px) if self.q == 1 else float(high_px)
                worst_pi = self.q * math.log(max(worst_px, 1e-12) / max(self.entry_px, 1e-12))
                if (self.peak_pi - worst_pi) >= self.cfg.k_emergency * active_sig:
                    stop_pi = self.peak_pi - self.cfg.k_emergency * active_sig
                    dec = AltheaDecision(
                        action="EXIT", direction=self.q, weight=self.weight, k_eff=self.cfg.k_emergency,
                        reason="macro_emergency", unrealized_log_ret=stop_pi, peak_log_ret=self.peak_pi,
                        cusum_halt=bool(out.halt), climax_ttl=self.climax_ttl,
                        ann_vol=ann_vol, stretch_sigma=self.q * stretch_raw,
                    )
                    self._reset_position()
                    return dec

            k_eff = self._k_effective(self.peak_pi)
            m_sig = self.peak_pi / max(active_sig, 1e-9)

            if self.cfg.use_climax_w2 and m_sig >= self.cfg.climax_start_s:
                rng_s = math.log(max(high_px, 1e-9) / max(low_px, 1e-9)) / max(active_sig, 1e-9)
                vol_ok = (volume is None) or (float(volume) / max(vol_med, 1.0) >= self.cfg.climax_vol_ratio)
                if rng_s >= self.cfg.climax_range_s and vol_ok:
                    self.climax_ttl = self.cfg.climax_window_bars

            if self.climax_ttl > 0:
                k_eff = min(k_eff, self.cfg.k_climax)
                self.climax_ttl -= 1

            if (self.peak_pi - self.pi) >= k_eff * active_sig:
                dec = AltheaDecision(
                    action="EXIT", direction=self.q, weight=self.weight, k_eff=k_eff,
                    reason="macro_trail", unrealized_log_ret=self.pi, peak_log_ret=self.peak_pi,
                    cusum_halt=bool(out.halt), climax_ttl=self.climax_ttl,
                    ann_vol=ann_vol, stretch_sigma=self.q * stretch_raw,
                )
                self._reset_position()
                return dec

            return AltheaDecision(
                action="HOLD", direction=self.q, weight=self.weight, k_eff=k_eff,
                reason="macro_hold", unrealized_log_ret=self.pi, peak_log_ret=self.peak_pi,
                cusum_halt=bool(out.halt), climax_ttl=self.climax_ttl,
                ann_vol=ann_vol, stretch_sigma=self.q * stretch_raw,
            )

        # Flat: evaluate incoming entry signal
        sig = int(np.sign(entry_signal))
        if sig == 0:
            return AltheaDecision(
                action="FLAT", direction=0, weight=0.0, k_eff=self.cfg.k_trail,
                reason="no_signal", unrealized_log_ret=0.0, peak_log_ret=0.0,
                cusum_halt=bool(out.halt), climax_ttl=0, ann_vol=ann_vol, stretch_sigma=0.0,
            )

        allow = (not out.halt) if self.cfg.use_cusum_veto else True
        reason = "entry_accepted"
        if self.cfg.use_cusum_veto and out.halt and self.cfg.use_dir_cusum and er >= self.cfg.er_thresh and (sig * net_move > 0.0):
            allow = True
            reason = "dir_cusum_override"
        if not allow:
            return AltheaDecision(
                action="VETO", direction=0, weight=0.0, k_eff=self.cfg.k_trail,
                reason="cusum_halt", unrealized_log_ret=0.0, peak_log_ret=0.0,
                cusum_halt=True, climax_ttl=0, ann_vol=ann_vol, stretch_sigma=sig * stretch_raw,
            )

        signed_stretch = sig * stretch_raw
        if self.cfg.max_entry_stretch is not None and signed_stretch > self.cfg.max_entry_stretch:
            return AltheaDecision(
                action="VETO", direction=0, weight=0.0, k_eff=self.cfg.k_trail,
                reason="stretch_veto", unrealized_log_ret=0.0, peak_log_ret=0.0,
                cusum_halt=bool(out.halt), climax_ttl=0, ann_vol=ann_vol, stretch_sigma=signed_stretch,
            )

        # Open new position with entry-locked volatility-targeted weight & entry-locked sigma
        self.q = sig
        self.weight = self._compute_weight(ann_vol)
        self.pi = 0.0
        self.peak_pi = 0.0
        self.climax_ttl = 0
        self.bars_held = 0
        self.entry_px = float(close_px)
        self.trade_sigma = (
            float(entry_sigma_macro)
            if (entry_sigma_macro is not None and math.isfinite(float(entry_sigma_macro)) and float(entry_sigma_macro) > 0.0)
            else self.sigma_macro
        )
        return AltheaDecision(
            action="ENTER_LONG" if sig > 0 else "ENTER_SHORT",
            direction=self.q, weight=self.weight, k_eff=self.cfg.k_trail,
            reason=reason, unrealized_log_ret=0.0, peak_log_ret=0.0,
            cusum_halt=bool(out.halt), climax_ttl=0, ann_vol=ann_vol, stretch_sigma=signed_stretch,
        )

    def _reset_position(self) -> None:
        self.q = 0
        self.weight = 1.0
        self.pi = 0.0
        self.peak_pi = 0.0
        self.climax_ttl = 0
        self.bars_held = 0
        self.trade_sigma = 0.0
        self.entry_px = 0.0

    def checkpoint(self) -> dict[str, Any]:
        """Serialize full live model state for crash-safe restart."""
        return {
            "cfg": asdict(self.cfg),
            "sigma_macro": self.sigma_macro,
            "fitted": self._fitted,
            "engine": self.engine.checkpoint() if self.engine is not None else None,
            "closes": list(self._closes),
            "vols": list(self._vols),
            "ewma_var": self._ewma_var,
            "prev_macro_close": self._prev_macro_close,
            "prev_micro_close": self._prev_micro_close,
            "q": self.q,
            "weight": self.weight,
            "pi": self.pi,
            "peak_pi": self.peak_pi,
            "climax_ttl": self.climax_ttl,
            "bars_held": self.bars_held,
            "trade_sigma": self.trade_sigma,
            "entry_px": self.entry_px,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        """Restore live model state from a checkpoint dictionary."""
        self.sigma_macro = float(snap["sigma_macro"])
        self._fitted = bool(snap["fitted"])
        if snap["engine"] is not None:
            v_cc = (self.sigma_macro ** 2) * self.cfg.macro_bars_per_year
            eri_cfg = ERIConfig(
                bars_per_year=self.cfg.macro_bars_per_year,
                Theta_H=12.0 / self.cfg.macro_bars_per_year,
                q01=0.005 * self.cfg.macro_bars_per_year,
                q10=0.005 * self.cfg.macro_bars_per_year,
                cost_bps=self.cfg.cost_bps,
                V_bar=v_cc,
                b_bar=math.log(max(v_cc, 1e-6)),
            )
            self.engine = ERIEngine(eri_cfg)
            self.engine.restore(snap["engine"])
        self._closes = deque(snap["closes"], maxlen=self._closes.maxlen)
        self._vols = deque(snap["vols"], maxlen=25)
        self._ewma_var = snap["ewma_var"]
        self._prev_macro_close = snap["prev_macro_close"]
        self._prev_micro_close = snap["prev_micro_close"]
        self.q = int(snap["q"])
        self.weight = float(snap["weight"])
        self.pi = float(snap["pi"])
        self.peak_pi = float(snap["peak_pi"])
        self.climax_ttl = int(snap["climax_ttl"])
        self.bars_held = int(snap["bars_held"])
        self.trade_sigma = float(snap.get("trade_sigma", 0.0))
        self.entry_px = float(snap.get("entry_px", 0.0))

    def backtest(
        self,
        df_5m: pd.DataFrame,
        train_macro_bars: int = 350,
        custom_macro_signals: pd.Series | None = None,
        micro_emergency_fn: Callable[[int, float], bool] | None = None,
    ) -> AltheaBacktestResult:
        """Run strictly causal end-to-end hybrid 5m/macro backtest using the live AltheaModel engine."""
        df_m = resample_ohlcv(df_5m, self.cfg.macro_rule)
        if len(df_m) <= train_macro_bars + self.cfg.slow_ma + 2:
            raise ValueError("Not enough macro bars for training calibration and warmup")

        bar_offset = df_m.index[1] - df_m.index[0] - pd.Timedelta(minutes=5)
        split_ts = df_m.index[train_macro_bars]
        df_m_tr = df_m.iloc[:train_macro_bars]
        df_m_te = df_m.iloc[train_macro_bars:]
        df_5m_te = df_5m.loc[df_5m.index >= split_ts].copy()

        self.fit(df_m_tr)
        self._reset_position()

        if custom_macro_signals is not None:
            sig_m = custom_macro_signals.reindex(df_m_te.index).fillna(0).astype(int).to_numpy()
        else:
            sig_m = ma_crossover_signals(df_m_te, fast=self.cfg.fast_ma, slow=self.cfg.slow_ma).to_numpy()

        has_vol = "volume" in df_m_te.columns
        macro_map: dict[pd.Timestamp, tuple[float, float, float, float, float | None, int]] = {}
        om, hm, lm, cm = (df_m_te[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
        vm = df_m_te["volume"].to_numpy(dtype=float) if has_vol else None
        for i in range(len(df_m_te)):
            close_ts = df_m_te.index[i] + bar_offset
            macro_map[close_ts] = (om[i], hm[i], lm[i], cm[i], (float(vm[i]) if vm is not None else None), int(sig_m[i]))

        c5 = df_5m_te["close"].to_numpy(dtype=float)
        idx5 = df_5m_te.index
        bpy_5m = int(round(self.cfg.macro_bars_per_year * (df_m.index[1] - df_m.index[0]) / pd.Timedelta(minutes=5)))
        c0 = self.cfg.cost_bps * 1e-4

        bar_rets = np.zeros(len(df_5m_te), dtype=float)
        trades: list[dict[str, Any]] = []
        reasons = {"macro_trail": 0, "micro_emergency": 0, "eod": 0}
        overrides, stretch_vetoes, climax_triggers = 0, 0, 0
        weights_used: list[float] = []
        bars_5m = 0

        for t in range(1, len(df_5m_te)):
            ts = idx5[t]
            lr_5m = math.log(c5[t] / c5[t - 1])
            prev_q, prev_w = self.q, self.weight
            if prev_q != 0:
                bar_rets[t] = prev_w * prev_q * lr_5m
                bars_5m += 1

            dec_micro = self.on_micro_bar(c5[t], micro_emergency_fn=micro_emergency_fn)
            if dec_micro.action == "EXIT":
                bar_rets[t] -= dec_micro.weight * c0
                trades.append({
                    "exit_time": ts, "direction": dec_micro.direction,
                    "bars_held": bars_5m / 12.0, "weight": dec_micro.weight,
                    "gross_log_ret": dec_micro.weight * dec_micro.unrealized_log_ret,
                    "net_log_ret": dec_micro.weight * (dec_micro.unrealized_log_ret - c0),
                    "peak_log_ret": dec_micro.peak_log_ret, "reason": "micro_emergency",
                })
                reasons["micro_emergency"] += 1
                bars_5m = 0
                continue

            m_bar = macro_map.get(ts)
            if m_bar is not None:
                o_m, h_m, l_m, c_m, v_m, e_sig = m_bar
                prev_ttl = self.climax_ttl
                dec_m = self.on_macro_bar(o_m, h_m, l_m, c_m, volume=v_m, entry_signal=e_sig, micro_already_updated=True)
                if self.climax_ttl > prev_ttl:
                    climax_triggers += 1
                if dec_m.action == "EXIT":
                    bar_rets[t] -= dec_m.weight * c0
                    trades.append({
                        "exit_time": ts, "direction": dec_m.direction,
                        "bars_held": bars_5m / 12.0, "weight": dec_m.weight,
                        "gross_log_ret": dec_m.weight * dec_m.unrealized_log_ret,
                        "net_log_ret": dec_m.weight * (dec_m.unrealized_log_ret - c0),
                        "peak_log_ret": dec_m.peak_log_ret, "reason": "macro_trail",
                    })
                    reasons["macro_trail"] += 1
                    bars_5m = 0
                elif dec_m.action in ("ENTER_LONG", "ENTER_SHORT"):
                    if dec_m.reason == "dir_cusum_override":
                        overrides += 1
                    weights_used.append(dec_m.weight)
                    bars_5m = 0
                elif dec_m.action == "VETO" and dec_m.reason == "stretch_veto":
                    stretch_vetoes += 1

        if self.q != 0:
            bar_rets[-1] -= self.weight * c0
            trades.append({
                "exit_time": idx5[-1], "direction": self.q,
                "bars_held": bars_5m / 12.0, "weight": self.weight,
                "gross_log_ret": self.weight * self.pi,
                "net_log_ret": self.weight * (self.pi - c0),
                "peak_log_ret": self.peak_pi, "reason": "eod",
            })
            reasons["eod"] += 1
            self._reset_position()

        tdf = pd.DataFrame(trades)
        met = compute_metrics(pd.Series(bar_rets, index=idx5), tdf, bpy_5m)
        avg_tax = (
            float((tdf["peak_log_ret"] - tdf["gross_log_ret"] / np.maximum(tdf["weight"], 1e-9)).mean() * 1e4)
            if not tdf.empty else 0.0
        )
        return AltheaBacktestResult(
            trades=tdf,
            metrics=met,
            exit_reasons=reasons,
            sigma_macro=self.sigma_macro,
            avg_peak_tax_bps=avg_tax,
            dir_cusum_overrides=overrides,
            stretch_vetoes=stretch_vetoes,
            climax_triggers=climax_triggers,
            avg_position_weight=float(np.mean(weights_used)) if weights_used else 1.0,
        )
