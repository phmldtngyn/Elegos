"""Command-line interface for Lathesis v1.0."""
from __future__ import annotations

import argparse
import json
import sys
import pandas as pd

from lathesis.config import LathesisConfig
from lathesis.model import LathesisModel


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    ts_col = "DateTime" if "DateTime" in df.columns else df.columns[0]
    df[ts_col] = pd.to_datetime(df[ts_col], utc=True)
    df = df.set_index(ts_col).sort_index()
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    if "volume" in df.columns:
        df["volume"] = df["volume"].astype(float)
    return df


def _get_preset(name: str, k_trail: float | None) -> LathesisConfig:
    if name == "macro_wave":
        return LathesisConfig.macro_wave(recommended_althea_k=6.0 if k_trail is None else k_trail)
    if name == "macro_wave_slow":
        return LathesisConfig.macro_wave_slow()
    if name == "macro_wave_fast":
        return LathesisConfig.macro_wave_fast()
    if name == "long_only":
        return LathesisConfig.long_only(recommended_althea_k=6.0 if k_trail is None else k_trail)
    if name == "symmetric":
        return LathesisConfig.symmetric(recommended_althea_k=6.0 if k_trail is None else k_trail)
    raise ValueError(f"Unknown preset: {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lathesis", description="Lathesis v1.0 — elegos Entry Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bt = sub.add_parser("backtest", help="Run strictly causal Lathesis + Althea backtest on OHLCV CSV")
    p_bt.add_argument("csv", help="Path to OHLCV CSV (1h or 4h)")
    p_bt.add_argument("--symbol", default="BTCUSDT")
    p_bt.add_argument("--preset", default="macro_wave", choices=["macro_wave", "macro_wave_slow", "macro_wave_fast", "long_only", "symmetric"])
    p_bt.add_argument("--k-trail", type=float, default=None, help="Override Althea k_trail multiplier")
    p_bt.add_argument("--target-vol", type=float, default=0.35)
    p_bt.add_argument("--cost-bps", type=float, default=10.0)
    p_bt.add_argument("--next-bar-open", action="store_true")
    p_bt.add_argument("--json", action="store_true", dest="as_json")

    p_sig = sub.add_parser("signals", help="Emit actionable EntrySignal events from OHLCV CSV")
    p_sig.add_argument("csv", help="Path to OHLCV CSV")
    p_sig.add_argument("--symbol", default="BTCUSDT")
    p_sig.add_argument("--preset", default="macro_wave", choices=["macro_wave", "macro_wave_slow", "macro_wave_fast", "long_only", "symmetric"])
    p_sig.add_argument("--tail", type=int, default=10, help="Number of most recent actionable signals to show")

    args = parser.parse_args(argv)
    df = _load_csv(args.csv)

    if args.cmd == "backtest":
        cfg = _get_preset(args.preset, args.k_trail)
        model = LathesisModel(cfg, symbol=args.symbol)
        res = model.backtest_with_althea(
            df,
            symbol=args.symbol,
            k_trail=args.k_trail,
            target_vol=args.target_vol,
            cost_bps=args.cost_bps,
            next_bar_open=args.next_bar_open,
        )
        if args.as_json:
            print(json.dumps({
                "symbol": res.symbol,
                "preset": args.preset,
                "metrics": res.metrics,
                "yearly_returns_pct": res.yearly_returns_pct,
                "avg_hold_days": res.avg_hold_days,
                "trades_per_year": res.trades_per_year,
            }, indent=2))
        else:
            m = res.metrics
            print(
                f"Lathesis v1.0 [{args.preset}] + Althea (k={cfg.recommended_althea_k:.1f}, VT={args.target_vol:.0%}, "
                f"fee={args.cost_bps:.0f}bps) on {res.symbol}"
            )
            print(
                f"  Trades={int(m['num_trades'])} ({res.trades_per_year:.1f}/yr, AvgHold={res.avg_hold_days:.1f}d) | "
                f"Net={m['total_return_pct']:+.2f}% | CAGR={m['cagr_pct']:+.2f}% | "
                f"Sharpe={m['annualized_sharpe']:+.2f} | MaxDD={m['max_drawdown_pct']:.2f}% | "
                f"Calmar={m['calmar']:.2f} | PF={m['profit_factor']:.2f}"
            )
            yr_str = "  Yearly: " + " | ".join(f"{y}: {v:+.1f}%" for y, v in res.yearly_returns_pct.items())
            print(yr_str)
        return 0

    if args.cmd == "signals":
        cfg = _get_preset(args.preset, None)
        model = LathesisModel(cfg, symbol=args.symbol)
        sigs = [s for s in model.generate_signals(df, symbol=args.symbol) if s.is_actionable]
        for s in sigs[-args.tail:]:
            print(json.dumps(s.to_dict()))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
