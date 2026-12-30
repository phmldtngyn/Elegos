"""LathesisModel — Live Streaming & Batch Causal Entry Engine + Coupled Althea Validator."""
from __future__ import annotations

from collections import deque
from typing import Any
import math
import numpy as np
import pandas as pd

from lathesis.config import LathesisConfig
from lathesis.contracts import EntrySignal, LathesisBacktestResult
from lathesis.features import compute_causal_features, resample_ohlcv


class LathesisModel:
    """Strictly causal Asymmetric Macro-Wave Entry Engine for project elegos.

    Supports:
      - Streaming bar-by-bar execution: `.warmup(df_macro)` + `.on_macro_bar(...) -> EntrySignal`
      - Exact state persistence: `.checkpoint()` / `.restore(state)`
      - Vectorized batch signal generation: `.generate_signals(df)` / `.signal_series(df)`
      - Coupled Lathesis + Althea historical validation: `.backtest_with_althea(df)`
    """

    def __init__(self, config: LathesisConfig | None = None, symbol: str = "BTCUSDT") -> None:
        self.cfg = config or LathesisConfig.macro_wave()
        self.symbol = symbol
        self._alpha_vol = 2.0 / (float(self.cfg.vol_span_bars) + 1.0)
        self._alpha_ema = 2.0 / (float(self.cfg.macro_ema_bars) + 1.0)
        self.reset()

    def reset(self) -> None:
        """Reset all streaming buffers to a clean initial state."""
        self._bar_count: int = 0
        self._prev_close: float | None = None
        self._ema_macro: float | None = None
        self._ewma_var: float | None = None
        self._highs: deque[float] = deque(maxlen=self.cfg.donchian_bars)
        self._lows: deque[float] = deque(maxlen=self.cfg.donchian_bars)
        self._log_closes: deque[float] = deque(maxlen=self.cfg.drift_bars + 1)
        self._lr_sq: deque[float] = deque(maxlen=self.cfg.sigma_bars)

    def _gate_direction(
        self, raw_side: int, close: float, ema_macro: float, z_drift: float
    ) -> tuple[int, str]:
        mode = self.cfg.direction_mode
        if raw_side == 0:
            return 0, "NO_ESCAPE"
        if mode == "sym":
            return raw_side, "ESCAPE_LONG_SYM" if raw_side == 1 else "ESCAPE_SHORT_SYM"
        if mode == "long_only":
            return (1, "ESCAPE_LONG_ONLY") if raw_side == 1 else (0, "VETO_LONG_ONLY")
        # Asymmetric macro regime gate
        if raw_side == 1:
            if close < ema_macro and z_drift < self.cfg.long_z_min:
                return 0, "VETO_LONG_DEEP_BEAR"
            return 1, "ESCAPE_LONG_ASYM"
        # raw_side == -1
        if close < ema_macro and z_drift < self.cfg.short_z_max:
            return -1, "ESCAPE_SHORT_ASYM"
        return 0, "VETO_SHORT_BULL_OR_RANGE"

    def on_macro_bar(
        self,
        timestamp: Any,
        open_px: float,
        high_px: float,
        low_px: float,
        close_px: float,
        volume: float = 1.0,
    ) -> EntrySignal:
        """Process one closed macro bar (strictly causal) and emit an EntrySignal."""
        _ = open_px, volume
        c = float(close_px)
        h = float(high_px)
        l = float(low_px)
        log_c = math.log(max(c, 1e-12))

        # 1. Compute prior-window Donchian bounds BEFORE appending bar t's high/low
        has_channel = len(self._highs) == self.cfg.donchian_bars
        hi_prior = max(self._highs) if has_channel else float("nan")
        lo_prior = min(self._lows) if has_channel else float("nan")

        # 2. Update return, EWMA vol, rolling sigma_macro, and macro EMA recursively
        if self._prev_close is None:
            lr = 0.0
            self._ema_macro = c
            self._ewma_var = 0.0
        else:
            lr = log_c - math.log(max(self._prev_close, 1e-12))
            self._ema_macro = self._alpha_ema * c + (1.0 - self._alpha_ema) * float(self._ema_macro)
            self._ewma_var = self._alpha_vol * (lr * lr) + (1.0 - self._alpha_vol) * float(self._ewma_var)

        self._prev_close = c
        self._lr_sq.append(lr * lr)
        self._log_closes.append(log_c)
        self._bar_count += 1

        sigma_fast = math.sqrt(max(float(self._ewma_var), 1e-12))
        ann_vol = math.sqrt(max(float(self._ewma_var), 1e-12) * float(self.cfg.macro_bars_per_year))
        min_sig = max(10, self.cfg.sigma_bars // 4)
        sigma_macro = (
            max(math.sqrt(sum(self._lr_sq) / len(self._lr_sq)), 1e-4)
            if len(self._lr_sq) >= min_sig
            else float("nan")
        )

        # Drift z-score over drift_bars
        if len(self._log_closes) == self.cfg.drift_bars + 1:
            ret_d = self._log_closes[-1] - self._log_closes[0]
            z_drift = ret_d / max(sigma_fast * math.sqrt(float(self.cfg.drift_bars)), 1e-6)
        else:
            z_drift = float("nan")

        # 3. Evaluate signal if warmup complete
        side = 0
        reason = "WARMUP"
        ch_level = float("nan")

        if self._bar_count > self.cfg.warmup_bars and has_channel and not math.isnan(z_drift):
            raw_side = 0
            if c > hi_prior:
                raw_side = 1
                ch_level = hi_prior
            elif c < lo_prior:
                raw_side = -1
                ch_level = lo_prior
            side, reason = self._gate_direction(raw_side, c, float(self._ema_macro), z_drift)

        # 4. Append bar t's high/low AFTER evaluating escape against prior channel
        self._highs.append(h)
        self._lows.append(l)

        return EntrySignal(
            timestamp=timestamp,
            symbol=self.symbol,
            side=side,
            entry_type=self.cfg.entry_type,
            price=c,
            sigma_macro=sigma_macro,
            ann_vol=ann_vol,
            z_drift_30d=z_drift,
            channel_level=ch_level,
            recommended_althea_k=self.cfg.recommended_althea_k,
            reason=reason,
        )

    def warmup(self, df_macro: pd.DataFrame) -> EntrySignal | None:
        """Warm up streaming state on historical macro bars (returns last bar's EntrySignal)."""
        self.reset()
        last_sig: EntrySignal | None = None
        has_vol = "volume" in df_macro.columns
        for ts, row in df_macro.iterrows():
            last_sig = self.on_macro_bar(
                timestamp=ts,
                open_px=float(row["open"]),
                high_px=float(row["high"]),
                low_px=float(row["low"]),
                close_px=float(row["close"]),
                volume=float(row["volume"]) if has_vol else 1.0,
            )
        return last_sig

    def checkpoint(self) -> dict[str, Any]:
        """Serialize complete streaming state to a JSON-compatible dictionary."""
        return {
            "symbol": self.symbol,
            "config": self.cfg.to_dict(),
            "bar_count": self._bar_count,
            "prev_close": self._prev_close,
            "ema_macro": self._ema_macro,
            "ewma_var": self._ewma_var,
            "highs": list(self._highs),
            "lows": list(self._lows),
            "log_closes": list(self._log_closes),
            "lr_sq": list(self._lr_sq),
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore streaming state bit-for-bit from a checkpoint dictionary."""
        self.symbol = str(state["symbol"])
        self._bar_count = int(state["bar_count"])
        self._prev_close = None if state["prev_close"] is None else float(state["prev_close"])
        self._ema_macro = None if state["ema_macro"] is None else float(state["ema_macro"])
        self._ewma_var = None if state["ewma_var"] is None else float(state["ewma_var"])
        self._highs = deque((float(x) for x in state["highs"]), maxlen=self.cfg.donchian_bars)
        self._lows = deque((float(x) for x in state["lows"]), maxlen=self.cfg.donchian_bars)
        self._log_closes = deque((float(x) for x in state["log_closes"]), maxlen=self.cfg.drift_bars + 1)
        self._lr_sq = deque((float(x) for x in state["lr_sq"]), maxlen=self.cfg.sigma_bars)

    def _prepare_macro(self, df: pd.DataFrame, already_macro: bool = False) -> pd.DataFrame:
        return df.sort_index() if already_macro else resample_ohlcv(df, self.cfg.macro_rule)

    def signal_series(self, df: pd.DataFrame, already_macro: bool = False) -> pd.Series:
        """Vectorized strictly causal signal series in {-1, 0, +1} on macro bars."""
        df_m = self._prepare_macro(df, already_macro=already_macro)
        f = compute_causal_features(df_m, self.cfg)
        n = len(df_m)
        sig = np.zeros(n, dtype=int)
        start = self.cfg.warmup_bars

        c = f["c"]
        hi = f["hi_prior"]
        lo = f["lo_prior"]
        ema = f["ema_macro"]
        zd = f["z_drift"]

        for t in range(start, n):
            if math.isnan(hi[t]) or math.isnan(zd[t]):
                continue
            raw = 1 if c[t] > hi[t] else (-1 if c[t] < lo[t] else 0)
            if raw != 0:
                s, _ = self._gate_direction(raw, float(c[t]), float(ema[t]), float(zd[t]))
                sig[t] = s
        return pd.Series(sig, index=df_m.index, name="lathesis_signal")

    def generate_signals(
        self, df: pd.DataFrame, symbol: str | None = None, already_macro: bool = False
    ) -> list[EntrySignal]:
        """Generate full list of EntrySignal handover events for all macro bars."""
        sym = symbol or self.symbol
        df_m = self._prepare_macro(df, already_macro=already_macro)
        f = compute_causal_features(df_m, self.cfg)
        n = len(df_m)
        start = self.cfg.warmup_bars
        out: list[EntrySignal] = []

        for t in range(n):
            c = float(f["c"][t])
            hi = float(f["hi_prior"][t])
            lo = float(f["lo_prior"][t])
            zd = float(f["z_drift"][t])
            if t < start or math.isnan(hi) or math.isnan(zd):
                side, reason, ch = 0, "WARMUP", float("nan")
            else:
                if c > hi:
                    raw, ch = 1, hi
                elif c < lo:
                    raw, ch = -1, lo
                else:
                    raw, ch = 0, float("nan")
                side, reason = self._gate_direction(raw, c, float(f["ema_macro"][t]), zd)
            out.append(
                EntrySignal(
                    timestamp=df_m.index[t],
                    symbol=sym,
                    side=side,
                    entry_type=self.cfg.entry_type,
                    price=c,
                    sigma_macro=float(f["sigma_macro"][t]),
                    ann_vol=float(f["ann_vol"][t]),
                    z_drift_30d=zd,
                    channel_level=ch,
                    recommended_althea_k=self.cfg.recommended_althea_k,
                    reason=reason,
                )
            )
        return out

    def backtest_with_althea(
        self,
        df: pd.DataFrame,
        symbol: str | None = None,
        already_macro: bool = False,
        k_trail: float | None = None,
        emergency_mult: float = 1.8,
        target_vol: float | None = 0.35,
        w_min: float = 0.20,
        w_max: float = 1.00,
        cost_bps: float = 10.0,
        next_bar_open: bool = False,
    ) -> LathesisBacktestResult:
        """Strictly causal historical validation of Lathesis paired with Althea's exit & VT mechanics."""
        sym = symbol or self.symbol
        df_m = self._prepare_macro(df, already_macro=already_macro)
        f = compute_causal_features(df_m, self.cfg)
        sig = self.signal_series(df_m, already_macro=True).to_numpy()

        o, h, l, c, lr = f["o"], f["h"], f["l"], f["c"], f["lr"]
        sigma_arr, ann_vol = f["sigma_macro"], f["ann_vol"]
        n = len(c)
        start = self.cfg.warmup_bars
        k_eff = float(self.cfg.recommended_althea_k if k_trail is None else k_trail)
        c0 = cost_bps * 1e-4

        q, pi, m, bh, t0 = 0, 0.0, 0.0, 0, -1
        entry_px = 0.0
        tr_sig = float(sigma_arr[start]) if start < n and not math.isnan(sigma_arr[start]) else 0.01
        w_pos = 1.0
        pending = 0

        bar_rets = np.zeros(n, dtype=float)
        trades: list[dict[str, Any]] = []

        for t in range(start, n):
            if next_bar_open and pending != 0 and q == 0:
                q = pending
                pending = 0
                pi, m, bh, t0 = 0.0, 0.0, 0, t
                entry_px = float(o[t])
                tr_sig = float(sigma_arr[t - 1])
                w_pos = (
                    float(np.clip(target_vol / max(float(ann_vol[t - 1]), 1e-6), w_min, w_max))
                    if target_vol is not None
                    else 1.0
                )
                sret = q * math.log(max(float(c[t]), 1e-12) / max(entry_px, 1e-12))
                bar_rets[t] += w_pos * sret
                pi += sret
                m = max(m, pi)
                bh += 1
            elif q != 0:
                sret = q * float(lr[t])
                bar_rets[t] += w_pos * sret
                pi += sret
                m = max(m, pi)
                bh += 1

            if q != 0:
                worst_px = float(l[t]) if q == 1 else float(h[t])
                worst_pi = q * math.log(max(worst_px, 1e-12) / max(entry_px, 1e-12))
                exit_now = False
                reason = ""
                if (m - worst_pi) >= (k_eff * emergency_mult) * tr_sig:
                    stop_pi = m - (k_eff * emergency_mult) * tr_sig
                    prev_step = (
                        q * math.log(max(float(c[t]), 1e-12) / max(entry_px, 1e-12))
                        if (bh == 1 and next_bar_open)
                        else q * float(lr[t])
                    )
                    prev_pi = pi - prev_step
                    bar_rets[t] = w_pos * (stop_pi - prev_pi)
                    pi = stop_pi
                    exit_now = True
                    reason = "EMERGENCY_BREAKER"
                elif (m - pi) >= k_eff * tr_sig:
                    exit_now = True
                    reason = "ALTHEA_TRAIL"

                if exit_now:
                    bar_rets[t] -= w_pos * c0
                    trades.append({
                        "entry_time": df_m.index[t0],
                        "exit_time": df_m.index[t],
                        "side": q,
                        "bars_held": bh,
                        "weight": w_pos,
                        "gross_log_ret": w_pos * pi,
                        "net_log_ret": w_pos * (pi - c0),
                        "peak_log_ret": m,
                        "reason": reason,
                    })
                    q, pi, m, bh, t0, entry_px = 0, 0.0, 0.0, 0, -1, 0.0
            elif sig[t] != 0 and not math.isnan(sigma_arr[t]):
                if next_bar_open:
                    pending = int(sig[t])
                else:
                    q = int(sig[t])
                    pi, m, bh, t0 = 0.0, 0.0, 0, t
                    entry_px = float(c[t])
                    tr_sig = float(sigma_arr[t])
                    w_pos = (
                        float(np.clip(target_vol / max(float(ann_vol[t]), 1e-6), w_min, w_max))
                        if target_vol is not None
                        else 1.0
                    )

        if q != 0:
            bar_rets[-1] -= w_pos * c0
            trades.append({
                "entry_time": df_m.index[t0],
                "exit_time": df_m.index[-1],
                "side": q,
                "bars_held": bh,
                "weight": w_pos,
                "gross_log_ret": w_pos * pi,
                "net_log_ret": w_pos * (pi - c0),
                "peak_log_ret": m,
                "reason": "END_OF_DATA",
            })

        s_ret = pd.Series(bar_rets[start:], index=df_m.index[start:], name=f"{sym}_ret")
        tdf = pd.DataFrame(trades)
        eq = np.exp(np.cumsum(s_ret.to_numpy())) if len(s_ret) else np.array([1.0])
        tot_ret = float((eq[-1] - 1.0) * 100.0)
        sd = float(s_ret.std(ddof=0)) if len(s_ret) else 0.0
        sharpe = (float(s_ret.mean()) / sd * math.sqrt(float(self.cfg.macro_bars_per_year))) if sd > 1e-12 else 0.0
        pk = np.maximum.accumulate(eq)
        max_dd = float(np.max(1.0 - eq / pk) * 100.0) if len(eq) else 0.0
        years = len(s_ret) / float(self.cfg.macro_bars_per_year)
        cagr = float((eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0) * 100.0) if len(eq) else 0.0
        calmar = cagr / max(max_dd, 1e-6)

        if len(tdf):
            wins = float(tdf.loc[tdf["net_log_ret"] > 0, "net_log_ret"].sum())
            losses = float(-tdf.loc[tdf["net_log_ret"] < 0, "net_log_ret"].sum())
            pf = wins / max(losses, 1e-12)
            wr = float((tdf["net_log_ret"] > 0).mean() * 100.0)
            bars_per_day = float(self.cfg.macro_bars_per_year) / 365.0
            avg_hold_days = float(tdf["bars_held"].mean() / bars_per_day)
        else:
            pf = wr = avg_hold_days = 0.0

        yearly: dict[int, float] = {}
        for yr in sorted(s_ret.index.year.unique()):
            sub = s_ret[s_ret.index.year == yr]
            if len(sub) > 10:
                yearly[int(yr)] = float((math.exp(sub.sum()) - 1.0) * 100.0)

        return LathesisBacktestResult(
            symbol=sym,
            trades=tdf,
            bar_returns=s_ret,
            metrics={
                "total_return_pct": tot_ret,
                "cagr_pct": cagr,
                "annualized_sharpe": sharpe,
                "max_drawdown_pct": max_dd,
                "calmar": calmar,
                "profit_factor": pf,
                "win_rate_pct": wr,
                "num_trades": float(len(tdf)),
            },
            yearly_returns_pct=yearly,
            avg_hold_days=avg_hold_days,
            trades_per_year=float(len(tdf)) / max(years, 1e-6),
        )
