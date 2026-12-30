"""Headless backtest runner, data validation, CUSUM calibration, and performance metrics."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import math
import numpy as np
import pandas as pd

from althea.calibration import CalibrationReport, calibrate_dynamics
from althea.config import ERIConfig
from althea.engine import ERIEngine, TradeState
from althea.solver import train_rbsde_coefficients


@dataclass
class BacktestResult:
    """Complete artifacts of a headless ERI backtest run."""

    bars: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float]
    cusum_calibration: tuple[float, float]
    calibrated_config: ERIConfig
    dynamics_report: CalibrationReport | None = None


def load_ohlcv_csv(csv_path: str | Path, bar_minutes: int = 5) -> pd.DataFrame:
    """Load, normalize, and validate OHLCV CSV data."""
    df = pd.read_csv(csv_path)
    col_map: dict[str, str] = {}
    for col in df.columns:
        low = col.strip().lower()
        if low in ("open", "o"):
            col_map[col] = "open"
        elif low in ("high", "h"):
            col_map[col] = "high"
        elif low in ("low", "l"):
            col_map[col] = "low"
        elif low in ("close", "c"):
            col_map[col] = "close"
        elif low in ("timestamp", "time", "date", "datetime", "open_time"):
            col_map[col] = "timestamp"

    df = df.rename(columns=col_map)
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required OHLC columns: {sorted(missing)}")

    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
        if ts.isna().any():
            ts = pd.to_datetime(df["timestamp"], unit="ms", errors="coerce", utc=True)
        df.index = ts
        df = df.drop(columns=["timestamp"])
    else:
        df.index = pd.date_range("2024-01-01", periods=len(df), freq=f"{bar_minutes}min", tz="UTC")

    df = df[["open", "high", "low", "close"]].astype(float).dropna()
    df = df.sort_index()
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("OHLC prices must be strictly positive")
    return df


def ma_crossover_signals(df: pd.DataFrame, fast: int = 12, slow: int = 48) -> pd.Series:
    """Generate strictly normalized entry signals in {-1, 0, +1} (never +-2)."""
    if fast >= slow or fast < 1:
        raise ValueError("Require 1 <= fast < slow")
    ma_fast = df["close"].rolling(fast, min_periods=fast).mean()
    ma_slow = df["close"].rolling(slow, min_periods=slow).mean()
    regime = np.where(ma_fast > ma_slow, 1, np.where(ma_fast < ma_slow, -1, 0))
    regime_s = pd.Series(regime, index=df.index, dtype=int)
    raw_cross = regime_s.diff().fillna(0)
    # Normalize crossovers strictly to {-1, 0, +1}
    return np.sign(raw_cross).astype(int)


def calibrate_cusum(engine: ERIEngine, df_train: pd.DataFrame) -> tuple[float, float]:
    """Calibrate Page's CUSUM strictly on df_train, then reset all filters cleanly."""
    engine.reset_filters(keep_cusum_calibration=False)
    dummy_trade = TradeState()
    log_liks: list[float] = []

    opens = df_train["open"].to_numpy()
    highs = df_train["high"].to_numpy()
    lows = df_train["low"].to_numpy()
    closes = df_train["close"].to_numpy()

    for n in range(1, len(df_train)):
        out = engine.step(
            O=float(opens[n]),
            H=float(highs[n]),
            L=float(lows[n]),
            C=float(closes[n]),
            C_prev=float(closes[n - 1]),
            trade_state=dummy_trade,
            q_override=0,
        )
        log_liks.append(out.log_lik)

    mu_0, std_0 = engine.cusum.calibrate(np.asarray(log_liks, dtype=float))
    # Reset filter state while preserving calibrated (mu_0, std_0)
    engine.reset_filters(keep_cusum_calibration=True)
    return mu_0, std_0


def compute_metrics(
    bar_returns: pd.Series,
    trades_df: pd.DataFrame,
    bars_per_year: int,
) -> dict[str, float]:
    """Compute time-indexed annualized Sharpe/Sortino and trade-level statistics."""
    r = bar_returns.to_numpy(dtype=float)
    cum_log_ret = np.cumsum(r)
    equity = np.exp(cum_log_ret)
    running_peak = np.maximum.accumulate(equity)
    drawdowns = (running_peak - equity) / np.maximum(running_peak, 1e-12)
    max_dd = float(np.max(drawdowns)) if drawdowns.size > 0 else 0.0

    mean_r = float(np.mean(r)) if r.size > 0 else 0.0
    std_r = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    ann_factor = math.sqrt(float(bars_per_year))
    sharpe = (mean_r / std_r) * ann_factor if std_r > 1e-12 else 0.0

    downside = np.minimum(r, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside ** 2))) if r.size > 0 else 0.0
    sortino = (mean_r / downside_dev) * ann_factor if downside_dev > 1e-12 else 0.0

    n_trades = int(len(trades_df))
    if n_trades > 0:
        pnls = trades_df["net_log_ret"].to_numpy(dtype=float)
        wins = pnls[pnls > 0]
        losses = pnls[pnls < 0]
        win_rate = float(len(wins) / n_trades)
        gross_win = float(np.sum(wins))
        gross_loss = float(np.abs(np.sum(losses)))
        profit_factor = gross_win / gross_loss if gross_loss > 1e-12 else float("inf")
        avg_bars = float(trades_df["bars_held"].mean())
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_bars = 0.0

    return {
        "total_return_pct": float((equity[-1] - 1.0) * 100.0) if equity.size > 0 else 0.0,
        "max_drawdown_pct": max_dd * 100.0,
        "annualized_sharpe": sharpe,
        "annualized_sortino": sortino,
        "n_trades": float(n_trades),
        "win_rate_pct": win_rate * 100.0,
        "profit_factor": profit_factor,
        "avg_bars_held": avg_bars,
    }


def run_backtest(
    df: pd.DataFrame,
    cfg: ERIConfig | None = None,
    train_bars: int = 1000,
    horizon_bars: int = 120,
    n_paths: int = 500,
    fast_ma: int = 12,
    slow_ma: int = 48,
    max_trades: int | None = None,
    seed: int = 42,
    auto_calibrate: bool = True,
) -> BacktestResult:
    """Run strictly causal out-of-sample backtest with zero train/test leakage."""
    cfg = cfg or ERIConfig()
    if len(df) < train_bars + slow_ma + 5:
        raise ValueError(
            f"DataFrame too short ({len(df)} bars) for train_bars={train_bars} and slow_ma={slow_ma}"
        )

    df_train = df.iloc[:train_bars].copy()
    df_test = df.iloc[train_bars:].copy()

    dynamics_report: CalibrationReport | None = None
    if auto_calibrate:
        cfg, dynamics_report = calibrate_dynamics(df_train, cfg)

    policy = train_rbsde_coefficients(
        cfg=cfg,
        n_paths=n_paths,
        horizon_bars=horizon_bars,
        seed=seed,
        symmetric_q=True,
    )
    engine = ERIEngine(cfg)
    engine.load_betas(policy.betas)
    cusum_cal = calibrate_cusum(engine, df_train)

    entries = ma_crossover_signals(df_test, fast=fast_ma, slow=slow_ma)
    trade = TradeState()

    opens = df_test["open"].to_numpy()
    highs = df_test["high"].to_numpy()
    lows = df_test["low"].to_numpy()
    closes = df_test["close"].to_numpy()
    entry_arr = entries.to_numpy()
    idx = df_test.index

    records: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    bar_strategy_rets = np.zeros(len(df_test), dtype=float)
    entry_time = None

    for n in range(1, len(df_test)):
        was_open = trade.is_open
        q_prev = trade.q
        out = engine.step(
            O=float(opens[n]),
            H=float(highs[n]),
            L=float(lows[n]),
            C=float(closes[n]),
            C_prev=float(closes[n - 1]),
            trade_state=trade,
        )

        # Mark-to-market bar log-return while holding a position
        bar_log_ret = math.log(float(closes[n]) / float(closes[n - 1]))
        if was_open:
            bar_strategy_rets[n] = q_prev * bar_log_ret

        action = "HOLD"
        if trade.is_open and out.exit_signal:
            net_ret = trade.Pi - cfg.c0
            bar_strategy_rets[n] -= cfg.c0
            trades.append(
                {
                    "entry_time": entry_time,
                    "exit_time": idx[n],
                    "direction": trade.q,
                    "entry_price": trade.entry_price,
                    "exit_price": float(closes[n]),
                    "bars_held": trade.bars_held,
                    "gross_log_ret": trade.Pi,
                    "net_log_ret": net_ret,
                    "exit_eri": out.eri,
                    "exit_reason": "ERI",
                }
            )
            trade.close_trade()
            action = "EXIT_ERI"
            if max_trades is not None and len(trades) >= max_trades:
                records.append(
                    {
                        "timestamp": idx[n],
                        "close": float(closes[n]),
                        "x_hat": out.x_hat,
                        "y_hat": out.y_hat,
                        "pi1": out.pi1,
                        "eri": out.eri,
                        "risk_rate": out.risk_rate,
                        "cusum_stat": out.cusum_stat,
                        "halt": out.halt,
                        "action": action,
                    }
                )
                bar_strategy_rets = bar_strategy_rets[: n + 1]
                break
        elif not trade.is_open and not out.halt and entry_arr[n] != 0:
            trade.open_trade(price=float(closes[n]), q=int(entry_arr[n]))
            entry_time = idx[n]
            action = "ENTRY_LONG" if trade.q == 1 else "ENTRY_SHORT"

        records.append(
            {
                "timestamp": idx[n],
                "close": float(closes[n]),
                "x_hat": out.x_hat,
                "y_hat": out.y_hat,
                "pi1": out.pi1,
                "eri": out.eri,
                "risk_rate": out.risk_rate,
                "cusum_stat": out.cusum_stat,
                "halt": out.halt,
                "action": action,
            }
        )

    # Close any open position at end of test window
    if trade.is_open:
        last_idx = min(len(bar_strategy_rets) - 1, len(df_test) - 1)
        net_ret = trade.Pi - cfg.c0
        bar_strategy_rets[last_idx] -= cfg.c0
        trades.append(
            {
                "entry_time": entry_time,
                "exit_time": idx[last_idx],
                "direction": trade.q,
                "entry_price": trade.entry_price,
                "exit_price": float(closes[last_idx]),
                "bars_held": trade.bars_held,
                "gross_log_ret": trade.Pi,
                "net_log_ret": net_ret,
                "exit_eri": 0.0,
                "exit_reason": "EOD",
            }
        )
        trade.close_trade()

    bars_df = pd.DataFrame(records).set_index("timestamp") if records else pd.DataFrame()
    trades_df = pd.DataFrame(trades)
    ret_series = pd.Series(bar_strategy_rets, index=idx[: len(bar_strategy_rets)])
    metrics = compute_metrics(ret_series, trades_df, cfg.bars_per_year)
    return BacktestResult(
        bars=bars_df,
        trades=trades_df,
        metrics=metrics,
        cusum_calibration=cusum_cal,
        calibrated_config=cfg,
        dynamics_report=dynamics_report,
    )
