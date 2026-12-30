"""Fetch real 6-year (2021-2026) Binance USD-M Futures 8h Funding Rates for BTC, ETH, SOL
and measure exact PnL / Sharpe / MaxDD / Calmar impact on the live 3-pillar elegos system.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

INTER = Path("/working_dir/c_f00ee7beca850018/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(INTER / "elegos_runner_pkg" / "src"))
sys.path.insert(0, str(INTER / "lathesis_pkg" / "src"))
sys.path.insert(0, str(INTER / "althea_pkg" / "src"))
sys.path.insert(0, str(INTER / "ananke_pkg" / "src"))

from ananke.model import resample_ohlcv_4h
from elegos_runner import ElegosOrchestrator, OHLCVBar, RunnerConfig

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def fetch_funding_history(symbol: str, start_str: str = "2021-01-01", end_str: str = "2026-12-30") -> pd.DataFrame:
    import io, zipfile
    from concurrent.futures import ThreadPoolExecutor

    cache = INTER / f"{symbol.lower()}_funding_6y.csv"
    if cache.exists():
        df = pd.read_csv(cache)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.set_index("timestamp").sort_index()

    months = [(y, m) for y in range(2021, 2027) for m in range(1, 13)]

    def fetch_month(ym: tuple[int, int]) -> pd.DataFrame | None:
        y, m = ym
        url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-{y}-{m:02d}.zip"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                cname = zf.namelist()[0]
                with zf.open(cname) as f:
                    dfm = pd.read_csv(f)
            return dfm
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=12) as ex:
        dfs = [d for d in ex.map(fetch_month, months) if d is not None and len(d) > 0]

    if not dfs:
        raise RuntimeError(f"Could not download Binance Vision funding archive for {symbol}")

    df = pd.concat(dfs, ignore_index=True)
    ts = pd.to_datetime(df["calc_time"].astype(np.int64), unit="ms", utc=True).dt.round("h")
    out = pd.DataFrame({
        "timestamp": ts,
        "funding_rate": df["last_funding_rate"].astype(float),
    }).drop_duplicates("timestamp").sort_values("timestamp")
    out.to_csv(cache, index=False)
    return out.set_index("timestamp")


def load_6y_4h_panel() -> dict[str, pd.DataFrame]:
    raw_4h = {}
    for sym, pre in [("BTCUSDT", "btc"), ("ETHUSDT", "eth"), ("SOLUSDT", "sol")]:
        d1 = pd.read_csv(INTER / f"{pre}_4y_21_24_1h.csv")
        d2 = pd.read_csv(INTER / f"{pre}_2y_1h.csv")
        df = pd.concat([d1, d2], ignore_index=True)
        tcol = df.columns[0]
        df[tcol] = pd.to_datetime(df[tcol], utc=True)
        df = df.set_index(tcol).sort_index()
        df = df[~df.index.duplicated(keep="first")][["open", "high", "low", "close", "volume"]].astype(float)
        raw_4h[sym] = resample_ohlcv_4h(df, "4h")
    common = None
    for df in raw_4h.values():
        common = df.index if common is None else common.intersection(df.index)
    common = common.sort_values()
    return {s: df.loc[common].copy() for s, df in raw_4h.items()}


def run_with_funding(
    panel_4h: dict[str, pd.DataFrame],
    funding_map: dict[str, pd.Series],
    k_trail: float = 6.0,
    target_vol: float = 0.55,
    w_min: float = 0.35,
    cost_bps: float = 10.0,
) -> dict:
    syms = tuple(panel_4h.keys())
    cfg = RunnerConfig(
        symbols=syms,
        cost_bps=cost_bps,
        althea_k_trail=k_trail,
        althea_target_vol=target_vol,
        althea_w_min=w_min,
        ananke_preset="canonical_r1",
    )
    orch = ElegosOrchestrator(cfg)
    orch.warmup_from_panel(panel_4h)

    idx = panel_4h[syms[0]].index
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
    # Align funding rates onto the 4h index (0.0 on non-funding bars 04:00, 12:00, 20:00 UTC)
    f_arrs = {s: funding_map[s].reindex(idx).fillna(0.0).to_numpy(float) for s in syms}

    r_no_fund = []
    r_with_fund = []
    ts_list = []
    long_fund_pnl = 0.0
    short_fund_pnl = 0.0
    long_fund_events = 0
    short_fund_events = 0

    for t in range(cfg.warmup_bars, len(idx)):
        ts = idx[t]
        # Positions open entering bar t pay/receive funding at bar t's open_time (00:00/08:00/16:00 UTC)
        fund_bar = 0.0
        for s in syms:
            f_rate = float(f_arrs[s][t])
            if f_rate != 0.0 and orch.althea[s].q != 0:
                q = orch.althea[s].q
                w = orch.locked_weights[s]
                # Long (q=+1) pays positive funding (-w*f); Short (q=-1) receives positive funding (+w*f)
                dfund = -q * w * f_rate
                fund_bar += dfund
                if q > 0:
                    long_fund_pnl += dfund
                    long_fund_events += 1
                else:
                    short_fund_pnl += dfund
                    short_fund_events += 1

        bars = {
            s: OHLCVBar(ts, float(arrs[s][0][t]), float(arrs[s][1][t]), float(arrs[s][2][t]), float(arrs[s][3][t]), float(arrs[s][4][t]))
            for s in syms
        }
        rep = orch.step_bar(ts, bars)
        r_no_fund.append(rep.bar_return)
        r_with_fund.append(rep.bar_return + fund_bar)
        ts_list.append(ts)

    def summarize(r_vec: np.ndarray) -> dict:
        eq = np.exp(np.cumsum(r_vec))
        net = (eq[-1] - 1.0) * 100.0
        yrs = len(r_vec) / 2190.0
        cagr = (eq[-1] ** (1.0 / yrs) - 1.0) * 100.0
        vol = float(np.std(r_vec) * math.sqrt(2190.0) * 100.0)
        sh = float((np.mean(r_vec) / max(np.std(r_vec), 1e-12)) * math.sqrt(2190.0))
        dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
        cal = cagr / max(dd, 1e-6)
        s_r = pd.Series(r_vec, index=pd.DatetimeIndex(ts_list))
        yr = {int(y): float((np.exp(g.sum()) - 1.0) * 100.0) for y, g in s_r.groupby(s_r.index.year)}
        return {"net": net, "cagr": cagr, "vol": vol, "sh": sh, "dd": dd, "cal": cal, "yr": yr}

    return {
        "no_fund": summarize(np.array(r_no_fund)),
        "with_fund": summarize(np.array(r_with_fund)),
        "long_fund_pct": long_fund_pnl * 100.0,
        "short_fund_pct": short_fund_pnl * 100.0,
        "net_fund_pct": (long_fund_pnl + short_fund_pnl) * 100.0,
        "long_events": long_fund_events,
        "short_events": short_fund_events,
    }


def main() -> None:
    print("=== 1. REAL BINANCE FUTURES 8H FUNDING RATE SUMMARY (2021-2026) ===")
    funding_map = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        df_f = fetch_funding_history(sym)
        funding_map[sym] = df_f["funding_rate"]
        ann_pct = df_f["funding_rate"].mean() * 3 * 365 * 100.0
        pos_pct = (df_f["funding_rate"] > 0).mean() * 100.0
        yr_ann = {int(y): g.mean() * 3 * 365 * 100.0 for y, g in df_f["funding_rate"].groupby(df_f.index.year)}
        ystr = " ".join(f"{y}:{v:+.1f}%" for y, v in sorted(yr_ann.items()))
        print(
            f"  {sym}: n={len(df_f):4d} | MeanAnn={ann_pct:+5.2f}%/yr | Pos={pos_pct:4.1f}% | "
            f"Min={df_f['funding_rate'].min()*100:+.3f}% Max={df_f['funding_rate'].max()*100:+.3f}%"
        )
        print(f"           Yearly Ann%: {ystr}")

    panel_4h = load_6y_4h_panel()
    print("\n=== 2. ELEGOS 3-PILLAR LIVE STREAMING: NO-FUNDING VS REAL 8H FUNDING (2021-2026, 10 bps RT) ===")
    for label, kw in [
        ("Conservative (k=6.0, tv=0.35, wmin=0.20)", dict(k_trail=6.0, target_vol=0.35, w_min=0.20)),
        ("Canonical    (k=6.0, tv=0.55, wmin=0.35)", dict(k_trail=6.0, target_vol=0.55, w_min=0.35)),
        ("MacroSlow    (k=7.5, tv=0.55, wmin=0.35)", dict(k_trail=7.5, target_vol=0.55, w_min=0.35)),
    ]:
        res = run_with_funding(panel_4h, funding_map, **kw)
        nf, wf = res["no_fund"], res["with_fund"]
        print(f"\n--- {label} ---")
        print(
            f"  No Funding  : Net={nf['net']:+6.1f}% | CAGR={nf['cagr']:+5.2f}% | Vol={nf['vol']:4.1f}% | "
            f"Sh={nf['sh']:+.2f} | DD={nf['dd']:4.1f}% | Cal={nf['cal']:.2f}"
        )
        print(
            f"  With Funding: Net={wf['net']:+6.1f}% | CAGR={wf['cagr']:+5.2f}% | Vol={wf['vol']:4.1f}% | "
            f"Sh={wf['sh']:+.2f} | DD={wf['dd']:4.1f}% | Cal={wf['cal']:.2f}"
        )
        print(
            f"  Funding Breakdown (6Y cumulative log-impact): "
            f"Long={res['long_fund_pct']:+5.2f}% ({res['long_events']} ev) | "
            f"Short={res['short_fund_pct']:+5.2f}% ({res['short_events']} ev) | "
            f"Net={res['net_fund_pct']:+5.2f}% (CAGR delta={wf['cagr']-nf['cagr']:+.2f}%/yr, Sh delta={wf['sh']-nf['sh']:+.3f})"
        )
        ynf = " ".join(f"{y}:{v:+.1f}%" for y, v in sorted(nf["yr"].items()))
        ywf = " ".join(f"{y}:{v:+.1f}%" for y, v in sorted(wf["yr"].items()))
        print(f"  Yearly NoFund  : {ynf}")
        print(f"  Yearly WithFund: {ywf}")


if __name__ == "__main__":
    main()
