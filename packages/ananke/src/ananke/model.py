"""AnankeAllocator — Live Streaming & Batch Causal Portfolio Risk-Budget Engine."""
from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence
import math
import numpy as np
import pandas as pd

from ananke.config import AnankeConfig
from ananke.contracts import (
    ActivePosition,
    AdmissionDecision,
    AllocationBudget,
    AnankeBacktestResult,
    TradeReceipt,
)
from ananke.graph import compute_directed_graph


def resample_ohlcv_4h(df: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """Strictly causal OHLCV resampling aligned to bar close."""
    out = pd.DataFrame({
        "open": df["open"].resample(rule).first(),
        "high": df["high"].resample(rule).max(),
        "low": df["low"].resample(rule).min(),
        "close": df["close"].resample(rule).last(),
        "volume": df["volume"].resample(rule).sum() if "volume" in df.columns else 1.0,
    }).dropna(subset=["open", "high", "low", "close"])
    return out


class AnankeAllocator:
    """Strictly causal Equal-Weight + R1 Systemic Phase-Brake Allocator for project elegos.

    Supports:
      - Streaming bar-by-bar execution: `.on_macro_bar(ts, closes)` -> `AllocationBudget`
      - Entry-time authorization: `.evaluate_entry(ts, symbol, side)` -> `AdmissionDecision`
      - Position lifecycle tracking: `.on_position_opened(...)`, `.on_trade_receipt(...)`
      - Exact state persistence: `.checkpoint()` / `.restore(state)`
      - Vectorized batch budget series: `.budget_frame(panel_4h)`
      - Coupled 3-pillar backtest (Lathesis v1.0 + Althea 4h + Ananke v1.0): `.backtest_elegos(...)`
    """

    def __init__(self, symbols: Sequence[str], config: AnankeConfig | None = None) -> None:
        syms = tuple(symbols)
        if not syms or len(set(syms)) != len(syms):
            raise ValueError("symbols must be a non-empty sequence of unique symbol names")
        self.symbols: tuple[str, ...] = syms
        self._sym_to_idx: dict[str, int] = {s: i for i, s in enumerate(syms)}
        self.cfg = config or AnankeConfig.canonical_r1()
        self.reset()

    def reset(self) -> None:
        n = len(self.symbols)
        self._bar_count: int = 0
        self._prev_closes: np.ndarray | None = None
        self._ret_buf: deque[np.ndarray] = deque(maxlen=self.cfg.graph_window_bars)
        self._B: np.ndarray = np.zeros((n, n), dtype=float)
        self._q_mean: float = 0.0
        self._v_in: np.ndarray = np.full(n, 1.0 / max(2 * n, 1), dtype=float)
        self._r_tot: float = 1.0
        self._active: dict[str, ActivePosition] = {}

    def _compute_r_tot(self, q_mean: float) -> float:
        if not self.cfg.use_r1_brake:
            return 1.0
        excess = max(0.0, float(q_mean) - self.cfg.q_thresh)
        span = max(self.cfg.q_ceil - self.cfg.q_thresh, 1e-6)
        raw = 1.0 - (excess / span) * (1.0 - self.cfg.r_min)
        return float(np.clip(raw, self.cfg.r_min, 1.0))

    def _make_budget(self, timestamp: Any) -> AllocationBudget:
        n = len(self.symbols)
        base_w = 1.0 / n
        weights = {s: base_w for s in self.symbols}
        eff = {s: self._r_tot * base_w for s in self.symbols}
        vuln = {s: float(self._v_in[i]) for i, s in enumerate(self.symbols)}
        return AllocationBudget(
            timestamp=timestamp,
            symbols=self.symbols,
            weights=weights,
            effective_budgets=eff,
            r_tot=self._r_tot,
            q_mean=self._q_mean,
            in_r1_regime=bool(self._q_mean > self.cfg.q_thresh),
            vulnerability=vuln,
        )

    def on_macro_bar(self, timestamp: Any, closes: Mapping[str, float]) -> AllocationBudget:
        """Process one closed macro bar across the universe and emit an AllocationBudget.

        The directed graph B(t) and R1 phase brake r_tot(t) update strictly on the slow clock
        (every `update_every_bars` bars once `graph_window_bars` returns are available).
        """
        cur_c = np.array([float(closes[s]) for s in self.symbols], dtype=float)
        if np.any(cur_c <= 0.0) or np.any(~np.isfinite(cur_c)):
            raise ValueError("All close prices must be finite and positive")

        if self._prev_closes is None:
            lr = np.zeros(len(self.symbols), dtype=float)
        else:
            lr = np.log(cur_c / self._prev_closes)
        self._prev_closes = cur_c
        self._ret_buf.append(lr)

        # Bar index t = self._bar_count (0-indexed); matches batch condition t >= W and t % update == 0
        t = self._bar_count
        if (
            t >= self.cfg.graph_window_bars
            and len(self._ret_buf) == self.cfg.graph_window_bars
            and (t % self.cfg.update_every_bars == 0)
        ):
            win = np.vstack(list(self._ret_buf))
            g = compute_directed_graph(win)
            self._B = g.B
            self._q_mean = g.q_mean
            self._v_in = g.v_in
            self._r_tot = self._compute_r_tot(self._q_mean)

        self._bar_count += 1
        return self._make_budget(timestamp)

    def evaluate_entry(self, timestamp: Any, symbol: str, side: int) -> AdmissionDecision:
        """Authorize or reject a candidate Lathesis EntrySignal without mutating open positions."""
        if symbol not in self._sym_to_idx:
            return AdmissionDecision(
                timestamp=timestamp, symbol=symbol, side=int(side), admitted=False,
                budget_cap=0.0, r_tot=self._r_tot, q_mean=self._q_mean,
                cluster_heat_lhs=1.0, reason="UNKNOWN_SYMBOL",
            )
        s = int(side)
        if s == 0:
            return AdmissionDecision(
                timestamp=timestamp, symbol=symbol, side=0, admitted=False,
                budget_cap=0.0, r_tot=self._r_tot, q_mean=self._q_mean,
                cluster_heat_lhs=1.0, reason="FLAT_SIGNAL",
            )

        n = len(self.symbols)
        idx = self._sym_to_idx[symbol]
        lhs = 1.0

        if self.cfg.heat_cap is not None:
            phi = np.zeros(n, dtype=float)
            for pos in self._active.values():
                if pos.side * s > 0 and pos.symbol in self._sym_to_idx:
                    k = self._sym_to_idx[pos.symbol]
                    r_k = pos.locked_weight * n
                    phi[k] += r_k
                    phi += self._B[:, k] * r_k
            lhs = float(math.exp(float(phi[idx])))
            if lhs > self.cfg.heat_cap:
                return AdmissionDecision(
                    timestamp=timestamp, symbol=symbol, side=s, admitted=False,
                    budget_cap=0.0, r_tot=self._r_tot, q_mean=self._q_mean,
                    cluster_heat_lhs=lhs, reason="REJECT_CLUSTER_HEAT",
                )

        budget_cap = self._r_tot / n
        return AdmissionDecision(
            timestamp=timestamp, symbol=symbol, side=s, admitted=True,
            budget_cap=budget_cap, r_tot=self._r_tot, q_mean=self._q_mean,
            cluster_heat_lhs=lhs, reason="ADMITTED",
        )

    def on_position_opened(self, symbol: str, side: int, locked_weight: float) -> None:
        """Record an opened position's entry-locked weight (never rebalanced mid-trade)."""
        if symbol not in self._sym_to_idx:
            raise ValueError(f"Unknown symbol: {symbol!r}")
        if side not in (-1, 1):
            raise ValueError("side must be -1 or +1")
        if locked_weight <= 0.0:
            raise ValueError("locked_weight must be positive")
        self._active[symbol] = ActivePosition(symbol=symbol, side=int(side), locked_weight=float(locked_weight))

    def on_trade_receipt(self, receipt: TradeReceipt) -> None:
        """Release an active position upon receiving Althea's closed TradeReceipt."""
        self._active.pop(receipt.symbol, None)

    @property
    def active_positions(self) -> dict[str, ActivePosition]:
        return dict(self._active)

    def checkpoint(self) -> dict[str, Any]:
        """Serialize complete streaming state to a JSON-compatible dictionary."""
        return {
            "symbols": list(self.symbols),
            "config": self.cfg.to_dict(),
            "bar_count": self._bar_count,
            "prev_closes": None if self._prev_closes is None else self._prev_closes.tolist(),
            "ret_buf": [row.tolist() for row in self._ret_buf],
            "B": self._B.tolist(),
            "q_mean": self._q_mean,
            "v_in": self._v_in.tolist(),
            "r_tot": self._r_tot,
            "active": {
                k: {"symbol": v.symbol, "side": v.side, "locked_weight": v.locked_weight}
                for k, v in self._active.items()
            },
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore streaming state bit-for-bit from a checkpoint dictionary."""
        if tuple(state["symbols"]) != self.symbols:
            raise ValueError("Checkpoint symbols do not match allocator universe")
        self._bar_count = int(state["bar_count"])
        self._prev_closes = (
            None if state["prev_closes"] is None else np.array(state["prev_closes"], dtype=float)
        )
        self._ret_buf = deque(
            (np.array(row, dtype=float) for row in state["ret_buf"]),
            maxlen=self.cfg.graph_window_bars,
        )
        self._B = np.array(state["B"], dtype=float)
        self._q_mean = float(state["q_mean"])
        self._v_in = np.array(state["v_in"], dtype=float)
        self._r_tot = float(state["r_tot"])
        self._active = {
            k: ActivePosition(
                symbol=str(v["symbol"]),
                side=int(v["side"]),
                locked_weight=float(v["locked_weight"]),
            )
            for k, v in state["active"].items()
        }

    def budget_frame(self, panel_4h: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        """Compute strictly causal batch AllocationBudget history across an aligned 4h panel."""
        idx = panel_4h[self.symbols[0]].index
        n_bars = len(idx)
        n = len(self.symbols)

        c_mat = np.column_stack([panel_4h[s]["close"].to_numpy(dtype=float) for s in self.symbols])
        lr_mat = np.zeros_like(c_mat)
        lr_mat[1:] = np.log(c_mat[1:] / c_mat[:-1])

        q_arr = np.zeros(n_bars, dtype=float)
        r_arr = np.ones(n_bars, dtype=float)
        cur_q = 0.0
        cur_r = 1.0
        W = self.cfg.graph_window_bars
        step = self.cfg.update_every_bars

        for t in range(n_bars):
            if t >= W and (t % step == 0):
                g = compute_directed_graph(lr_mat[t - W + 1 : t + 1, :])
                cur_q = g.q_mean
                cur_r = self._compute_r_tot(cur_q)
            q_arr[t] = cur_q
            r_arr[t] = cur_r

        out = pd.DataFrame(
            {
                "q_mean": q_arr,
                "r_tot": r_arr,
                "in_r1_regime": q_arr > self.cfg.q_thresh,
                "per_asset_budget": r_arr / n,
            },
            index=idx,
        )
        return out

    def backtest_elegos(
        self,
        panel_raw: Mapping[str, pd.DataFrame],
        already_macro: bool = False,
        donchian_bars: int = 120,
        macro_ema_bars: int = 240,
        drift_bars: int = 180,
        sigma_bars: int = 180,
        vol_span_bars: int = 84,
        k_trail: float = 6.0,
        emergency_mult: float = 1.8,
        target_vol: float = 0.35,
        w_min: float = 0.20,
        w_max: float = 1.00,
        cost_bps: float = 10.0,
        next_bar_open: bool = True,
    ) -> AnankeBacktestResult:
        """Self-contained coupled 3-pillar backtest: Lathesis v1.0 + Althea 4h + Ananke v1.0.

        Uses the exact canonical Lathesis v1.0 asymmetric macro-wave entry and Althea 4h
        Directional CUSUM + Entry-Time VT exit rules, coupled through Ananke's live streaming API.
        """
        panel_4h: dict[str, pd.DataFrame] = {}
        for s in self.symbols:
            df_s = panel_raw[s].sort_index()
            panel_4h[s] = df_s if already_macro else resample_ohlcv_4h(df_s, self.cfg.macro_rule)

        common_idx = None
        for s in self.symbols:
            common_idx = panel_4h[s].index if common_idx is None else common_idx.intersection(panel_4h[s].index)
        common_idx = common_idx.sort_values()
        panel_4h = {s: panel_4h[s].loc[common_idx] for s in self.symbols}

        n_bars = len(common_idx)
        n = len(self.symbols)
        warmup = max(donchian_bars + 1, drift_bars + 1, sigma_bars, self.cfg.graph_window_bars)
        c0 = cost_bps * 1e-4

        o_mat = np.zeros((n_bars, n), dtype=float)
        h_mat = np.zeros((n_bars, n), dtype=float)
        l_mat = np.zeros((n_bars, n), dtype=float)
        c_mat = np.zeros((n_bars, n), dtype=float)
        lr_mat = np.zeros((n_bars, n), dtype=float)
        sig_mat = np.zeros((n_bars, n), dtype=int)
        sigma_mat = np.full((n_bars, n), np.nan, dtype=float)
        ann_vol_mat = np.full((n_bars, n), np.nan, dtype=float)

        for j, s in enumerate(self.symbols):
            df_m = panel_4h[s]
            o = df_m["open"].to_numpy(dtype=float)
            h = df_m["high"].to_numpy(dtype=float)
            l = df_m["low"].to_numpy(dtype=float)
            c = df_m["close"].to_numpy(dtype=float)
            o_mat[:, j], h_mat[:, j], l_mat[:, j], c_mat[:, j] = o, h, l, c

            s_c = pd.Series(c, index=common_idx)
            s_h = pd.Series(h, index=common_idx)
            s_l = pd.Series(l, index=common_idx)
            lr = np.log(s_c / s_c.shift(1)).fillna(0.0)
            lr_mat[:, j] = lr.to_numpy(dtype=float)

            hi_prior = s_h.rolling(donchian_bars, min_periods=donchian_bars).max().shift(1).to_numpy()
            lo_prior = s_l.rolling(donchian_bars, min_periods=donchian_bars).min().shift(1).to_numpy()
            ema_macro = s_c.ewm(span=macro_ema_bars, adjust=False).mean().to_numpy()
            ewma_var = (lr * lr).ewm(span=vol_span_bars, adjust=False).mean().clip(lower=1e-12)
            sigma_fast = np.sqrt(ewma_var).to_numpy()
            ann_vol_mat[:, j] = np.sqrt(ewma_var * float(self.cfg.macro_bars_per_year)).to_numpy()
            min_sig = max(10, sigma_bars // 4)
            sigma_mat[:, j] = np.sqrt(
                (lr * lr).rolling(sigma_bars, min_periods=min_sig).mean()
            ).clip(lower=1e-4).to_numpy()
            ret_d = np.log(s_c / s_c.shift(drift_bars)).to_numpy()
            z_drift = ret_d / np.maximum(sigma_fast * math.sqrt(float(drift_bars)), 1e-6)

            for t in range(warmup, n_bars):
                if math.isnan(hi_prior[t]) or math.isnan(z_drift[t]):
                    continue
                if c[t] > hi_prior[t]:
                    if not (c[t] < ema_macro[t] and z_drift[t] < -1.00):
                        sig_mat[t, j] = 1
                elif c[t] < lo_prior[t]:
                    if c[t] < ema_macro[t] and z_drift[t] < -0.50:
                        sig_mat[t, j] = -1

        # Stream through AnankeAllocator for exact live-engine parity
        self.reset()
        pos_side = np.zeros(n, dtype=int)
        pos_pi = np.zeros(n, dtype=float)
        pos_m = np.zeros(n, dtype=float)
        pos_entry_px = np.zeros(n, dtype=float)
        pos_tr_sig = np.zeros(n, dtype=float)
        pos_w = np.zeros(n, dtype=float)
        pending = np.zeros(n, dtype=int)

        port_rets = np.zeros(n_bars, dtype=float)
        gross_exp = np.zeros(n_bars, dtype=float)
        q_series = np.zeros(n_bars, dtype=float)
        r_series = np.ones(n_bars, dtype=float)
        n_trades = n_sig = n_rej = 0

        for t in range(n_bars):
            ts = common_idx[t]
            bar_r = 0.0
            just_opened = np.zeros(n, dtype=bool)

            # 1. Execute pending Next-Bar Open orders using Ananke's strictly t-1 state (before bar t close)
            if next_bar_open and t >= warmup:
                for i, sym in enumerate(self.symbols):
                    if pending[i] != 0 and pos_side[i] == 0:
                        cand = int(pending[i])
                        pending[i] = 0
                        n_sig += 1
                        dec = self.evaluate_entry(ts, sym, cand)
                        if not dec.admitted:
                            n_rej += 1
                            continue
                        w_vt = float(np.clip(target_vol / max(float(ann_vol_mat[t - 1, i]), 1e-6), w_min, w_max))
                        locked_w = dec.budget_cap * w_vt
                        pos_side[i] = cand
                        pos_pi[i] = 0.0
                        pos_m[i] = 0.0
                        pos_entry_px[i] = float(o_mat[t, i])
                        pos_tr_sig[i] = float(sigma_mat[t - 1, i])
                        pos_w[i] = locked_w
                        self.on_position_opened(sym, cand, locked_w)

                        sret = cand * math.log(max(float(c_mat[t, i]), 1e-12) / max(pos_entry_px[i], 1e-12))
                        bar_r += pos_w[i] * sret
                        pos_pi[i] += sret
                        pos_m[i] = max(pos_m[i], pos_pi[i])
                        just_opened[i] = True

            # 2. Mark-to-market & Althea 4h exit checks
            if t >= warmup:
                for i, sym in enumerate(self.symbols):
                    q = pos_side[i]
                    if q == 0:
                        continue
                    if not just_opened[i]:
                        sret = q * float(lr_mat[t, i])
                        bar_r += pos_w[i] * sret
                        pos_pi[i] += sret
                        if pos_pi[i] > pos_m[i]:
                            pos_m[i] = pos_pi[i]
                    else:
                        sret = q * math.log(max(float(c_mat[t, i]), 1e-12) / max(pos_entry_px[i], 1e-12))

                    worst_px = float(l_mat[t, i]) if q == 1 else float(h_mat[t, i])
                    worst_pi = q * math.log(max(worst_px, 1e-12) / max(pos_entry_px[i], 1e-12))
                    exit_now = False
                    reason = ""
                    if (pos_m[i] - worst_pi) >= (k_trail * emergency_mult) * pos_tr_sig[i]:
                        stop_pi = pos_m[i] - (k_trail * emergency_mult) * pos_tr_sig[i]
                        prev_pi = pos_pi[i] - sret
                        bar_r += pos_w[i] * ((stop_pi - prev_pi) - sret)
                        pos_pi[i] = stop_pi
                        exit_now = True
                        reason = "EMERGENCY_BREAKER"
                    elif (pos_m[i] - pos_pi[i]) >= k_trail * pos_tr_sig[i]:
                        exit_now = True
                        reason = "ALTHEA_TRAIL"

                    if exit_now:
                        bar_r -= pos_w[i] * c0
                        n_trades += 1
                        self.on_trade_receipt(
                            TradeReceipt(
                                timestamp=ts, symbol=sym, side=q,
                                entry_price=float(pos_entry_px[i]), exit_price=float(c_mat[t, i]),
                                locked_weight=float(pos_w[i]), net_log_return=float(pos_w[i] * (pos_pi[i] - c0)),
                                reason=reason,
                            )
                        )
                        pos_side[i] = 0
                        pos_pi[i] = pos_m[i] = pos_w[i] = 0.0

            # 3. Update Ananke slow-clock state at bar t close
            closes_map = {sym: float(c_mat[t, i]) for i, sym in enumerate(self.symbols)}
            budget = self.on_macro_bar(ts, closes_map)
            q_series[t] = budget.q_mean
            r_series[t] = budget.r_tot

            # 4. Evaluate new signals at bar t close
            if t >= warmup:
                for i, sym in enumerate(self.symbols):
                    if pos_side[i] == 0 and sig_mat[t, i] != 0 and not math.isnan(sigma_mat[t, i]):
                        if next_bar_open:
                            pending[i] = int(sig_mat[t, i])
                        else:
                            cand = int(sig_mat[t, i])
                            n_sig += 1
                            dec = self.evaluate_entry(ts, sym, cand)
                            if not dec.admitted:
                                n_rej += 1
                                continue
                            w_vt = float(np.clip(target_vol / max(float(ann_vol_mat[t, i]), 1e-6), w_min, w_max))
                            locked_w = dec.budget_cap * w_vt
                            pos_side[i] = cand
                            pos_pi[i] = 0.0
                            pos_m[i] = 0.0
                            pos_entry_px[i] = float(c_mat[t, i])
                            pos_tr_sig[i] = float(sigma_mat[t, i])
                            pos_w[i] = locked_w
                            self.on_position_opened(sym, cand, locked_w)

            port_rets[t] = bar_r
            gross_exp[t] = float(np.sum(pos_w))

        for i in range(n):
            if pos_side[i] != 0:
                port_rets[-1] -= pos_w[i] * c0
                n_trades += 1

        r_act = port_rets[warmup:]
        idx_act = common_idx[warmup:]
        eq = np.exp(np.cumsum(r_act))
        net_pct = float((eq[-1] - 1.0) * 100.0)
        years = len(r_act) / float(self.cfg.macro_bars_per_year)
        cagr_pct = float((eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0)
        vol_pct = float(np.std(r_act) * math.sqrt(float(self.cfg.macro_bars_per_year)) * 100.0)
        sharpe = float((np.mean(r_act) / max(np.std(r_act), 1e-12)) * math.sqrt(float(self.cfg.macro_bars_per_year)))
        max_dd_pct = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
        calmar = cagr_pct / max(max_dd_pct, 1e-6)

        s_r = pd.Series(r_act, index=idx_act, name="portfolio_return")
        yearly = {int(yr): float((np.exp(grp.sum()) - 1.0) * 100.0) for yr, grp in s_r.groupby(s_r.index.year)}

        return AnankeBacktestResult(
            symbols=self.symbols,
            bar_returns=s_r,
            gross_exposure=pd.Series(gross_exp[warmup:], index=idx_act, name="gross_exposure"),
            q_series=pd.Series(q_series[warmup:], index=idx_act, name="q_mean"),
            r_tot_series=pd.Series(r_series[warmup:], index=idx_act, name="r_tot"),
            metrics={
                "net_return_pct": net_pct,
                "cagr_pct": cagr_pct,
                "ann_vol_pct": vol_pct,
                "sharpe": sharpe,
                "max_dd_pct": max_dd_pct,
                "calmar": calmar,
                "avg_exposure_pct": float(np.mean(gross_exp[warmup:]) * 100.0),
            },
            yearly_returns_pct=yearly,
            total_trades=n_trades,
            rejected_signals=n_rej,
            total_signals=n_sig,
        )
