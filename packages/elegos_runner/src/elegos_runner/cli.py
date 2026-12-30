"""CLI for elegos-runner: init, step, daemon, status, and offline CSV replay."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ananke.model import resample_ohlcv_4h
from elegos_runner.config import DEFAULT_SYMBOLS, RunnerConfig
from elegos_runner.feed import BinanceVisionFeed
from elegos_runner.orchestrator import ElegosOrchestrator


def _state_file(state_dir: str) -> Path:
    return Path(state_dir) / "state.json"


def _load_csv_4h(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], utc=True)
    df = df.set_index(tcol).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    # Resample to 4h if bar spacing < 4h
    if len(df) >= 2 and (df.index[1] - df.index[0]) < pd.Timedelta(hours=4):
        return resample_ohlcv_4h(df, "4h")
    return df


def _next_4h_sleep_seconds(buffer_sec: int = 15) -> float:
    now = time.time()
    step = 4 * 3600
    next_close = ((int(now) // step) + 1) * step
    return max(5.0, (next_close - now) + float(buffer_sec))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="elegos-runner", description="Project elegos 3-Pillar 4h Paper-Trading CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Warm up all 3 pillars from Binance 4h candles and write state.json")
    p_init.add_argument("--state-dir", required=True, help="Directory for state.json, equity.csv, trades.csv")
    p_init.add_argument("--symbols", nargs="+", default=list(DEFAULT_SYMBOLS))
    p_init.add_argument("--equity", type=float, default=10_000.0)
    p_init.add_argument("--cost-bps", type=float, default=10.0)
    p_init.add_argument("--ananke-preset", default="canonical_r1", choices=["canonical_r1", "r1_with_heat_cap", "equal_weight"])

    p_step = sub.add_parser("step", help="Fetch latest closed 4h Binance bars, advance state, and save checkpoint")
    p_step.add_argument("--state-dir", required=True)
    p_step.add_argument("--fetch-limit", type=int, default=24, help="Recent 4h bars to fetch per step")

    p_daemon = sub.add_parser("daemon", help="Continuously wake after each 4h candle close and run step")
    p_daemon.add_argument("--state-dir", required=True)
    p_daemon.add_argument("--poll-buffer-sec", type=int, default=15)

    p_status = sub.add_parser("status", help="Print current equity, drawdown, R1 phase state, and open positions")
    p_status.add_argument("--state-dir", required=True)

    p_rep = sub.add_parser("replay", help="Offline end-to-end 3-pillar replay on local OHLCV CSV files")
    p_rep.add_argument("csv_files", nargs="+")
    p_rep.add_argument("--cost-bps", type=float, default=10.0)
    p_rep.add_argument("--ananke-preset", default="canonical_r1", choices=["canonical_r1", "r1_with_heat_cap", "equal_weight"])
    p_rep.add_argument("--k-trail", type=float, default=6.0)
    p_rep.add_argument("--target-vol", type=float, default=0.55)

    args = parser.parse_args(argv)

    if args.cmd == "init":
        cfg = RunnerConfig(
            symbols=tuple(args.symbols),
            initial_equity=args.equity,
            cost_bps=args.cost_bps,
            ananke_preset=args.ananke_preset,
        )
        feed = BinanceVisionFeed(base_url=cfg.base_url, interval=cfg.macro_interval, user_agent=cfg.user_agent)
        panel = feed.fetch_aligned_panel(cfg.symbols, limit=cfg.warmup_bars + 10)
        orch = ElegosOrchestrator(cfg)
        last_w = orch.warmup_from_panel(panel)
        reports = orch.step_dataframe(panel)
        sf = orch.save_checkpoint(_state_file(args.state_dir))
        orch.flush_ledgers(args.state_dir, reports)
        print(
            f"Initialized elegos-runner [{cfg.ananke_preset}] | Coins={len(cfg.symbols)} | "
            f"WarmupEnd={last_w} | CatchupBars={len(reports)} | Equity={orch.equity:.2f} | State={sf}"
        )
        return 0

    if args.cmd == "step":
        sf = _state_file(args.state_dir)
        orch = ElegosOrchestrator.load_checkpoint(sf)
        feed = BinanceVisionFeed(base_url=orch.cfg.base_url, interval=orch.cfg.macro_interval, user_agent=orch.cfg.user_agent)
        panel = feed.fetch_aligned_panel(orch.symbols, limit=args.fetch_limit)
        reports = orch.step_dataframe(panel)
        orch.save_checkpoint(sf)
        orch.flush_ledgers(args.state_dir, reports)
        if not reports:
            print(f"No new closed 4h bars since {orch.last_processed_ts} | Equity={orch.equity:.2f}")
        else:
            last = reports[-1]
            print(
                f"Processed {len(reports)} bar(s) through {last.timestamp} | Equity={last.equity:.2f} | "
                f"Exp={last.gross_exposure*100:.1f}% | q={last.q_mean:.3f} (R1={last.in_r1_regime}, r_tot={last.r_tot:.3f}) | "
                f"Entries={list(last.entries)} | Exits={list(last.exits)}"
            )
        return 0

    if args.cmd == "status":
        orch = ElegosOrchestrator.load_checkpoint(_state_file(args.state_dir))
        dd = (1.0 - orch.equity / max(orch.peak_equity, 1e-12)) * 100.0
        open_pos = {
            s: f"{'LONG' if orch.althea[s].q > 0 else 'SHORT'}@{orch.entry_prices[s]:.4f} (w={orch.locked_weights[s]:.3f})"
            for s in orch.symbols
            if orch.althea[s].q != 0
        }
        print(
            f"elegos-runner status [{orch.cfg.ananke_preset}] | LastBar={orch.last_processed_ts} | "
            f"Equity={orch.equity:.2f} (DD={dd:.2f}%) | Trades={orch.total_trades}"
        )
        print(
            f"  Ananke R1: q_mean={orch.ananke._q_mean:.4f} | in_R1={orch.ananke._q_mean > orch._ana_cfg.q_thresh} | "
            f"r_tot={orch.ananke._r_tot:.4f} | GrossExp={sum(orch.locked_weights.values())*100:.1f}%"
        )
        print(f"  Open Positions ({len(open_pos)}): {open_pos if open_pos else 'FLAT'}")
        return 0

    if args.cmd == "daemon":
        sf = _state_file(args.state_dir)
        while True:
            orch = ElegosOrchestrator.load_checkpoint(sf)
            feed = BinanceVisionFeed(base_url=orch.cfg.base_url, interval=orch.cfg.macro_interval, user_agent=orch.cfg.user_agent)
            panel = feed.fetch_aligned_panel(orch.symbols, limit=12)
            reports = orch.step_dataframe(panel)
            if reports:
                orch.save_checkpoint(sf)
                orch.flush_ledgers(args.state_dir, reports)
                last = reports[-1]
                print(f"[{last.timestamp}] Equity={last.equity:.2f} q={last.q_mean:.3f} r_tot={last.r_tot:.3f}", flush=True)
            time.sleep(_next_4h_sleep_seconds(args.poll_buffer_sec))

    # Offline CSV replay
    raw_map: dict[str, pd.DataFrame] = {}
    for fp in args.csv_files:
        sym = Path(fp).stem.split("_")[0].upper()
        if sym in raw_map:
            sym = Path(fp).stem.upper()
        raw_map[sym] = _load_csv_4h(fp)
    common = None
    for df in raw_map.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    panel = {s: df.loc[common] for s, df in raw_map.items()}

    cfg = RunnerConfig(symbols=tuple(panel.keys()), cost_bps=args.cost_bps, ananke_preset=args.ananke_preset, althea_k_trail=args.k_trail, althea_target_vol=args.target_vol)
    orch = ElegosOrchestrator(cfg)
    orch.warmup_from_panel(panel)
    reports = orch.step_dataframe(panel)
    r = np.array([rep.bar_return for rep in reports], dtype=float)
    eq = np.exp(np.cumsum(r))
    net = (eq[-1] - 1.0) * 100.0
    yrs = len(r) / 2190.0
    cagr = (eq[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    vol = float(np.std(r) * math.sqrt(2190.0) * 100.0)
    sh = float((np.mean(r) / max(np.std(r), 1e-12)) * math.sqrt(2190.0))
    dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
    cal = cagr / max(dd, 1e-6)
    print(
        f"elegos-runner replay [{cfg.ananke_preset}] | Coins={len(cfg.symbols)} | Bars={len(r)} | "
        f"Net={net:+.2f}% | CAGR={cagr:+.2f}% | Vol={vol:.2f}% | Sharpe={sh:+.2f} | "
        f"MaxDD={dd:.2f}% | Calmar={cal:.2f} | Trades={orch.total_trades}"
    )
    return 0
