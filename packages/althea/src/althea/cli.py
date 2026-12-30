"""CLI entry point for Althea (`python3 -m althea --csv BTC_5m.csv --preset late_entry`)."""
from __future__ import annotations

import argparse
from althea.backtest import load_ohlcv_csv
from althea.model import AltheaConfig, AltheaModel


def main() -> None:
    p = argparse.ArgumentParser(description="Run Althea hybrid exit & risk model on 5m OHLCV CSV.")
    p.add_argument("--csv", required=True, help="Path to 5m OHLC(V) CSV file.")
    p.add_argument("--preset", choices=["early_entry", "late_entry", "altcoin_momentum"], default="late_entry")
    p.add_argument("--train-macro-bars", type=int, default=350, help="Macro bars for causal calibration.")
    p.add_argument("--cost-bps", type=float, default=10.0, help="Round-trip execution cost in bps.")
    p.add_argument("--target-vol", type=float, default=0.35, help="Annualized volatility target (0 to disable).")
    args = p.parse_args()

    df = load_ohlcv_csv(args.csv)
    tv = None if args.target_vol <= 0 else args.target_vol
    cfg = getattr(AltheaConfig, args.preset)(target_vol=tv, cost_bps=args.cost_bps)
    model = AltheaModel(cfg)
    res = model.backtest(df, train_macro_bars=args.train_macro_bars)

    m = res.metrics
    print(f"=== Althea ({args.preset}) Results ===")
    print(f"  Trades: {int(m['n_trades'])} | Net Return: {m['total_return_pct']:+.2f}% | Sharpe: {m['annualized_sharpe']:+.2f}")
    print(f"  Max DD: {m['max_drawdown_pct']:.2f}% | Win Rate: {m['win_rate_pct']:.1f}% | Profit Factor: {m['profit_factor']:.2f}")
    print(f"  Avg Weight: {res.avg_position_weight:.2f} | Stretch Vetoes: {res.stretch_vetoes} | Climax Triggers: {res.climax_triggers}")
    print(f"  Exit Reasons: {res.exit_reasons}")


if __name__ == "__main__":
    main()
