"""End-to-End Integration Test of all 3 packaged elegos pillars:
  1. Lathesis v1.0.0 (LathesisModel — streaming Asymmetric Macro-Wave 4h Entry)
  2. Althea v1.0.0   (AltheaModel   — live HamiltonFilter + PageCUSUM + Dir-CUSUM + Entry-VT + Trail)
  3. Ananke v1.0.0   (AnankeAllocator — live 24h slow-clock R1 Phase Brake + Event Contracts)

Runs strictly causally bar-by-bar with zero shared internal state (communicating ONLY via Event Contracts),
plus a full mid-stream JSON checkpoint/restore bit-for-bit parity test across all 3 engines.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

INTER = Path("/working_dir/c_f00ee7beca850018/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(INTER / "lathesis_pkg" / "src"))
sys.path.insert(0, str(INTER / "althea_pkg" / "src"))
sys.path.insert(0, str(INTER / "ananke_pkg" / "src"))

from lathesis import LathesisConfig, LathesisModel
from althea import AltheaConfig, AltheaModel
from ananke import AnankeAllocator, AnankeConfig, TradeReceipt
from ananke.model import resample_ohlcv_4h


def load_1h_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    tcol = df.columns[0]
    df[tcol] = pd.to_datetime(df[tcol], utc=True)
    df = df.set_index(tcol).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def load_panel_4h(coin_paths: dict[str, list[Path]]) -> dict[str, pd.DataFrame]:
    raw_4h: dict[str, pd.DataFrame] = {}
    for sym, paths in coin_paths.items():
        df1h = pd.concat([load_1h_csv(p) for p in paths]).sort_index()
        df1h = df1h[~df1h.index.duplicated(keep="first")]
        raw_4h[sym] = resample_ohlcv_4h(df1h, "4h")
    common = None
    for df in raw_4h.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    return {sym: df.loc[common].copy() for sym, df in raw_4h.items()}


def run_elegos_live_stream(
    panel_4h: dict[str, pd.DataFrame],
    ananke_cfg: AnankeConfig,
    cost_bps: float = 10.0,
    checkpoint_at_bar: int | None = None,
) -> dict[str, Any]:
    """Wire LathesisModel + AltheaModel + AnankeAllocator bar-by-bar via Event Contracts."""
    syms = list(panel_4h.keys())
    idx = panel_4h[syms[0]].index
    n_bars = len(idx)
    warmup = 240  # 40 days of 4h bars strictly causal warmup for Lathesis + Althea.fit() + Ananke graph

    lat_cfg = LathesisConfig.macro_wave(recommended_althea_k=6.0)
    alt_cfg = AltheaConfig(
        macro_rule="4h",
        macro_bars_per_year=365 * 6,
        cost_bps=cost_bps,
        k_trail=6.0,
        k_emergency=10.8,
        use_ratchet=False,
        use_climax_w2=False,
        use_dir_cusum=True,
        er_window=24,
        er_thresh=0.35,
        max_entry_stretch=None,
        target_vol=0.35,
        vol_span_bars=84,
        w_min=0.20,
        w_max=1.00,
    )

    lathesis: dict[str, LathesisModel] = {s: LathesisModel(lat_cfg, symbol=s) for s in syms}
    althea: dict[str, AltheaModel] = {s: AltheaModel(alt_cfg) for s in syms}
    ananke = AnankeAllocator(syms, config=ananke_cfg)

    # Strictly causal warmup on [0:warmup] (zero future data seen by Althea.fit or Lathesis/Ananke)
    for s in syms:
        df_w = panel_4h[s].iloc[:warmup]
        althea[s].fit(df_w)
        lathesis[s].warmup(df_w)
    for t in range(warmup):
        ts = idx[t]
        ananke.on_macro_bar(ts, {s: float(panel_4h[s]["close"].iloc[t]) for s in syms})

    # Live streaming loop [warmup .. n_bars - 1]
    c0 = cost_bps * 1e-4
    locked_w: dict[str, float] = {s: 0.0 for s in syms}
    entry_px: dict[str, float] = {s: 0.0 for s in syms}
    prev_c: dict[str, float] = {s: float(panel_4h[s]["close"].iloc[warmup - 1]) for s in syms}

    port_rets = np.zeros(n_bars, dtype=float)
    gross_exp = np.zeros(n_bars, dtype=float)
    n_trades = 0
    n_lat_signals = 0
    n_ananke_rej = 0
    n_althea_veto = 0
    exit_reasons: dict[str, int] = {}

    # Pre-extract numpy arrays for fast bar-by-bar stepping
    arrs = {
        s: (
            panel_4h[s]["open"].to_numpy(float),
            panel_4h[s]["high"].to_numpy(float),
            panel_4h[s]["low"].to_numpy(float),
            panel_4h[s]["close"].to_numpy(float),
            panel_4h[s]["volume"].to_numpy(float),
        )
        for s in syms
    }

    for t in range(warmup, n_bars):
        ts = idx[t]

        # Optional mid-stream full-system JSON checkpoint & restore test
        if checkpoint_at_bar is not None and t == checkpoint_at_bar:
            snap = json.dumps({
                "lathesis": {s: lathesis[s].checkpoint() for s in syms},
                "althea": {s: althea[s].checkpoint() for s in syms},
                "ananke": ananke.checkpoint(),
            })
            loaded = json.loads(snap)
            lathesis = {s: LathesisModel(lat_cfg, symbol=s) for s in syms}
            althea = {s: AltheaModel(alt_cfg) for s in syms}
            for s in syms:
                lathesis[s].restore(loaded["lathesis"][s])
                althea[s].fit(panel_4h[s].iloc[:warmup])
                althea[s].restore(loaded["althea"][s])
            ananke = AnankeAllocator(syms, config=ananke_cfg)
            ananke.restore(loaded["ananke"])

        # Step 1: Update Ananke 24h slow-clock state with closed bar prices
        closes_map = {s: float(arrs[s][3][t]) for s in syms}
        ananke.on_macro_bar(ts, closes_map)

        bar_r = 0.0
        for s in syms:
            o, h, l, c, v = (
                float(arrs[s][0][t]),
                float(arrs[s][1][t]),
                float(arrs[s][2][t]),
                float(arrs[s][3][t]),
                float(arrs[s][4][t]),
            )
            lr = math.log(max(c, 1e-12) / max(prev_c[s], 1e-12))

            # Step 2: Mark-to-market currently open position before Althea exit check
            was_open = althea[s].q != 0
            open_dir = althea[s].q
            open_w = locked_w[s]
            if was_open:
                bar_r += open_w * open_dir * lr

            # Step 3: Lathesis evaluates macro bar -> EntrySignal
            esig = lathesis[s].on_macro_bar(ts, o, h, l, c, v)
            admitted_side = 0
            adm_budget = 0.0
            if (not was_open) and esig.is_actionable:
                n_lat_signals += 1
                adm = ananke.evaluate_entry(ts, s, esig.side)
                if adm.admitted:
                    admitted_side = esig.side
                    adm_budget = adm.budget_cap
                else:
                    n_ananke_rej += 1

            # Step 4: Althea processes bar (exit check if open, or entry/veto check if flat)
            dec = althea[s].on_macro_bar(o, h, l, c, volume=v, entry_signal=admitted_side, entry_sigma_macro=esig.sigma_macro if admitted_side != 0 else None)

            if dec.action == "EXIT":
                if dec.reason == "macro_emergency":
                    prev_pi = open_dir * math.log(max(prev_c[s], 1e-12) / max(entry_px[s], 1e-12))
                    bar_r += open_w * ((dec.unrealized_log_ret - prev_pi) - open_dir * lr)
                bar_r -= open_w * c0
                n_trades += 1
                exit_reasons[dec.reason] = exit_reasons.get(dec.reason, 0) + 1
                ananke.on_trade_receipt(
                    TradeReceipt(
                        timestamp=ts, symbol=s, side=open_dir,
                        entry_price=entry_px[s], exit_price=c,
                        locked_weight=open_w, net_log_return=open_w * (dec.unrealized_log_ret - c0),
                        reason=dec.reason,
                    )
                )
                locked_w[s] = 0.0
                entry_px[s] = 0.0
            elif dec.action in ("ENTER_LONG", "ENTER_SHORT"):
                w_final = adm_budget * dec.weight
                locked_w[s] = w_final
                entry_px[s] = c
                ananke.on_position_opened(s, dec.direction, w_final)
            elif dec.action == "VETO":
                n_althea_veto += 1

            prev_c[s] = c

        port_rets[t] = bar_r
        gross_exp[t] = sum(locked_w.values())

    # Close remaining open positions at end of sample
    for s in syms:
        if locked_w[s] > 0.0:
            port_rets[-1] -= locked_w[s] * c0
            n_trades += 1

    r = port_rets[warmup:]
    idx_a = idx[warmup:]
    eq = np.exp(np.cumsum(r))
    net = (eq[-1] - 1.0) * 100.0
    yrs = len(r) / 2190.0
    cagr = (eq[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    vol = float(np.std(r) * math.sqrt(2190.0) * 100.0)
    sh = float((np.mean(r) / max(np.std(r), 1e-12)) * math.sqrt(2190.0))
    dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
    cal = cagr / max(dd, 1e-6)
    s_r = pd.Series(r, index=idx_a)
    yearly = {int(yr): float((np.exp(g.sum()) - 1.0) * 100.0) for yr, g in s_r.groupby(s_r.index.year)}

    return {
        "net": net, "cagr": cagr, "vol": vol, "sharpe": sh, "dd": dd, "calmar": cal,
        "trades": n_trades, "lat_sig": n_lat_signals, "ananke_rej": n_ananke_rej,
        "althea_veto": n_althea_veto, "exp": float(np.mean(gross_exp[warmup:]) * 100.0),
        "yearly": yearly, "exit_reasons": exit_reasons, "r": r,
    }


def main() -> None:
    panel_8c = load_panel_4h({
        k: [INTER / f"{k.lower()}_2y_1h.csv"]
        for k in ["BTC", "ETH", "SOL", "BNB", "XRP", "AVAX", "DOGE", "LINK"]
    })
    panel_3c = load_panel_4h({
        "BTC": [INTER / "btc_4y_21_24_1h.csv", INTER / "btc_2y_1h.csv"],
        "ETH": [INTER / "eth_4y_21_24_1h.csv", INTER / "eth_2y_1h.csv"],
        "SOL": [INTER / "sol_4y_21_24_1h.csv", INTER / "sol_2y_1h.csv"],
    })

    print("=== ELEGOS 3-PILLAR LIVE STREAMING E2E INTEGRATION TEST ===")
    print("(LathesisModel v1.0 + AltheaModel v1.0 [Hamilton/PageCUSUM/Dir-CUSUM/VT] + AnankeAllocator v1.0)\n")

    for label, panel in [
        ("TESTBED 1: 8-COIN UNIVERSE (2025-2026)", panel_8c),
        ("TESTBED 2: 3-COIN 6-YEAR UNIVERSE (2021-2026)", panel_3c),
    ]:
        print(f"--- {label} ---")
        for cost in (10.0, 20.0):
            for cname, cfg in [
                ("Ananke OFF (Equal-Weight)", AnankeConfig.equal_weight()),
                ("Ananke v1.0 (canonical_r1)", AnankeConfig.canonical_r1()),
            ]:
                res = run_elegos_live_stream(panel, cfg, cost_bps=cost)
                ystr = " ".join(f"{yr}:{v:+.1f}%" for yr, v in sorted(res["yearly"].items()))
                print(
                    f"  [{cost:2.0f}bps] {cname:<27s} | Net={res['net']:+6.1f}% | CAGR={res['cagr']:+5.1f}% | "
                    f"Vol={res['vol']:4.1f}% | Sh={res['sharpe']:+.2f} | DD={res['dd']:4.1f}% | "
                    f"Cal={res['calmar']:.2f} | Trd={res['trades']:3d} (AltVeto={res['althea_veto']:2d}) | Exp={res['exp']:4.1f}%"
                )
                if cost == 10.0:
                    print(f"          Yearly: {ystr}")

    # Full-system mid-stream JSON checkpoint/restore parity test across all 3 engines
    print("\n--- FULL 3-PILLAR CHECKPOINT / RESTORE PARITY TEST (8-COIN MID-STREAM) ---")
    r_full = run_elegos_live_stream(panel_8c, AnankeConfig.canonical_r1(), cost_bps=10.0, checkpoint_at_bar=None)["r"]
    r_ckpt = run_elegos_live_stream(panel_8c, AnankeConfig.canonical_r1(), cost_bps=10.0, checkpoint_at_bar=2000)["r"]
    max_diff = float(np.max(np.abs(r_full - r_ckpt)))
    print(f"  Max absolute bar-return diff (full vs JSON-restored at bar 2000): {max_diff:.3e}")
    assert max_diff < 1e-12, f"Checkpoint parity failed: {max_diff}"
    print("  PASS: Bit-for-bit deterministic recovery across Lathesis + Althea + Ananke!")


if __name__ == "__main__":
    main()
