"""Command-line interface for Ananke v1.0."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from ananke.config import AnankeConfig
from ananke.model import AnankeAllocator, resample_ohlcv_4h


def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], utc=True)
    df = df.set_index(tcol).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def _preset(name: str, heat_cap: float | None) -> AnankeConfig:
    if name == "canonical_r1":
        cfg = AnankeConfig.canonical_r1()
    elif name == "r1_with_heat_cap":
        cfg = AnankeConfig.r1_with_heat_cap(heat_cap=4.0 if heat_cap is None else heat_cap)
    elif name == "equal_weight":
        cfg = AnankeConfig.equal_weight()
    else:
        raise ValueError(f"Unknown preset: {name!r}")
    if heat_cap is not None and name != "r1_with_heat_cap":
        d = cfg.to_dict()
        d["heat_cap"] = heat_cap
        cfg = AnankeConfig(**d)
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ananke", description="Ananke v1.0 Portfolio Risk-Budget CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    for cmd_name, help_txt in [
        ("budget", "Compute latest causal R1 phase state and AllocationBudget from OHLCV CSVs"),
        ("backtest", "Run coupled Lathesis v1.0 + Althea 4h + Ananke v1.0 portfolio backtest"),
    ]:
        p = sub.add_parser(cmd_name, help=help_txt)
        p.add_argument("csv_files", nargs="+", help="One or more OHLCV CSV files (1h or 4h)")
        p.add_argument("--preset", default="canonical_r1", choices=["canonical_r1", "r1_with_heat_cap", "equal_weight"])
        p.add_argument("--heat-cap", type=float, default=None, help="Optional EJP Eq.1 heat_cap override")
        p.add_argument("--already-macro", action="store_true", help="Input CSVs are already 4h bars")
        if cmd_name == "backtest":
            p.add_argument("--cost-bps", type=float, default=10.0, help="Round-trip cost in bps (default 10.0)")
            p.add_argument("--next-bar-open", action="store_true", help="Fill entries at next bar open")

    args = parser.parse_args(argv)
    cfg = _preset(args.preset, args.heat_cap)

    panel: dict[str, pd.DataFrame] = {}
    for fp in args.csv_files:
        sym = Path(fp).stem.split("_")[0].upper()
        if sym in panel:
            sym = Path(fp).stem.upper()
        panel[sym] = _load_csv(fp)

    alloc = AnankeAllocator(list(panel.keys()), config=cfg)

    if args.cmd == "budget":
        panel_4h = {s: (df if args.already_macro else resample_ohlcv_4h(df, cfg.macro_rule)) for s, df in panel.items()}
        common = None
        for df in panel_4h.values():
            common = df.index if common is None else common.intersection(df.index)
        common = common.sort_values()
        panel_4h = {s: df.loc[common] for s, df in panel_4h.items()}
        bf = alloc.budget_frame(panel_4h)
        last = bf.iloc[-1]
        print(f"Ananke v1.0 [{args.preset}] | Universe={list(panel.keys())} | LastBar={bf.index[-1]}")
        print(
            f"  q_mean={last['q_mean']:.4f} | in_R1={bool(last['in_r1_regime'])} | "
            f"r_tot={last['r_tot']:.4f} | per_asset_budget={last['per_asset_budget']:.4f}"
        )
        return 0

    res = alloc.backtest_elegos(
        panel,
        already_macro=args.already_macro,
        cost_bps=args.cost_bps,
        next_bar_open=args.next_bar_open,
    )
    m = res.metrics
    ystr = " ".join(f"{yr}:{v:+.1f}%" for yr, v in sorted(res.yearly_returns_pct.items()))
    print(
        f"Ananke v1.0 Backtest [{args.preset}] | Coins={len(res.symbols)} | "
        f"Fill={'NBO' if args.next_bar_open else 'Close'} | Cost={args.cost_bps:.0f}bps"
    )
    print(
        f"  Net={m['net_return_pct']:+.2f}% | CAGR={m['cagr_pct']:+.2f}% | Vol={m['ann_vol_pct']:.2f}% | "
        f"Sharpe={m['sharpe']:+.2f} | MaxDD={m['max_dd_pct']:.2f}% | Calmar={m['calmar']:.2f}"
    )
    print(
        f"  Trades={res.total_trades} | Rejected={res.rejected_signals}/{res.total_signals} | "
        f"AvgExp={m['avg_exposure_pct']:.1f}% | Yearly: {ystr}"
    )
    return 0
