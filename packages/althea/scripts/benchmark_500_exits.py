"""Isolated 500-Entry Multi-Regime & Black-Swan Exit Engine Benchmark.
Samples 500 stratified entry points (100 per archetype) from REAL Binance 1h OHLCV data
spanning 2021 China Crash, 2022 FTX Collapse, 2025-2026 BTC 2Y, ETH 2026, and SOL 2026:
  1. Good Trend (n=100)
  2. Choppy Winner / Shakeout (n=100)
  3. Bad / Wrong-Way Entry (n=100)
  4. Sideways / Dead Chop (n=100)
  5. Black-Swan Shocks (n=100: 50 Adverse Flash Crashes + 50 Favorable Windfall Shocks)

Evaluates ERI v6.1 strictly causally (trailing 30d sigma, zero lookahead) vs:
  - Hold 72h (Passive)
  - Fixed Bracket SL/TP (+/- 2.5 sigma)
  - Static 3.0 sigma Close-Trail
  - ERI v6.1 (k=2.5, Ratchet + ClimaxW2)
  - ERI v6.1 (k=3.0, Ratchet + ClimaxW2)
"""
import gzip
import json
import math
import time
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd

out_dir = Path(__file__).resolve().parents[1] / "data_cache"
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
BPY = 365 * 24
CAL_BARS = 24 * 30  # 30 days trailing sigma calibration
HORIZON = 72        # 72 hours (3 days) evaluation window per trade


def fetch_klines_cached(symbol: str, start_utc: str, end_utc: str, cache_name: str) -> pd.DataFrame:
    cache_path = out_dir / cache_name
    if cache_path.exists():
        return pd.read_csv(cache_path, index_col="DateTime", parse_dates=True)
    start_ms = int(pd.Timestamp(start_utc, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_utc, tz="UTC").timestamp() * 1000)
    rows = []
    cur = start_ms
    while cur < end_ms:
        url = (
            f"https://data-api.binance.vision/api/v3/klines"
            f"?symbol={symbol}&interval=1h&startTime={cur}&endTime={end_ms}&limit=250"
        )
        data = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    raw_b = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        raw_b = gzip.decompress(raw_b)
                    data = json.loads(raw_b.decode("utf-8"))
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(0.4 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        last_open = int(data[-1][0])
        if last_open <= cur:
            break
        cur = last_open + 1
        time.sleep(0.02)
    df = pd.DataFrame(
        rows,
        columns=["open_time", "open", "high", "low", "close", "volume", "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"],
    )
    df["DateTime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("DateTime")[["open", "high", "low", "close", "volume"]].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(cache_path)
    return df


print("Loading multi-regime datasets (including 2021 China Crash & 2022 FTX Collapse)...")
datasets = {
    "BTC_2021_Crash": fetch_klines_cached("BTCUSDT", "2021-04-01 00:00:00", "2021-06-30 23:59:59", "btc_2021_crash_1h.csv"),
    "BTC_2022_FTX":   fetch_klines_cached("BTCUSDT", "2022-10-01 00:00:00", "2022-12-31 23:59:59", "btc_2022_ftx_1h.csv"),
    "BTC_2025_2026":  pd.read_csv(out_dir / "btc_2y_1h.csv", index_col="DateTime", parse_dates=True),
    "ETH_2026":       pd.read_csv(out_dir / "eth_1y_1h.csv", index_col="DateTime", parse_dates=True),
    "SOL_2026":       pd.read_csv(out_dir / "sol_1y_1h.csv", index_col="DateTime", parse_dates=True),
}

# Precompute arrays & strictly causal trailing 30d sigma + 24h median volume for each dataset
pre = {}
for name, df in datasets.items():
    c = df["close"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    v = df["volume"].to_numpy(dtype=float)
    logc = np.log(c)
    lr = np.diff(logc, prepend=logc[0])
    # Strictly causal trailing 720-bar RMS log-return (same v_cc formula as ERI)
    sig_tr = pd.Series(lr ** 2).shift(1).rolling(CAL_BARS, min_periods=CAL_BARS).mean().pow(0.5).to_numpy()
    vol_med = pd.Series(v).shift(1).rolling(24, min_periods=5).median().bfill().to_numpy()
    log_hl = np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9))
    pre[name] = {"df": df, "c": c, "h": h, "l": l, "v": v, "lr": lr, "sig": sig_tr, "vol_med": vol_med, "log_hl": log_hl}
    print(f"  {name:15s}: {len(df):5d} bars | Close {c[0]:8.1f} -> {c[-1]:8.1f} | min={c.min():8.1f}, max={c.max():8.1f}")

# Step 1: Scan candidate (dataset, t0, q) with 6-hour spacing to avoid overlapping duplicates
pools = {
    "1_Good_Trend": [],
    "2_Choppy_Winner": [],
    "3_Bad_WrongWay": [],
    "4_Sideways_Chop": [],
    "5A_BlackSwan_Adverse": [],
    "5B_BlackSwan_Favorable": [],
}

for name, d in pre.items():
    c, lr, sig = d["c"], d["lr"], d["sig"]
    n = len(c)
    for t0 in range(CAL_BARS, n - HORIZON - 1, 6):
        s0 = sig[t0]
        if np.isnan(s0) or s0 <= 1e-6:
            continue
        fwd_lr = lr[t0 + 1 : t0 + HORIZON + 1]
        for q in (1, -1):
            path = np.cumsum(q * fwd_lr)
            mfe = max(0.0, float(np.max(path)))
            mae = min(0.0, float(np.min(path)))  # negative
            t_mfe = int(np.argmax(path))
            # Check worst 4-hour shock & 1-hour shock inside first 24h
            first24_1h = q * fwd_lr[:24]
            first24_4h = np.convolve(q * fwd_lr[:24], np.ones(4), mode="valid")
            min_1h = float(np.min(first24_1h))
            max_1h = float(np.max(first24_1h))
            min_4h = float(np.min(first24_4h))
            max_4h = float(np.max(first24_4h))

            # Pre-peak max drawdown (for Choppy Winner)
            if t_mfe >= 2:
                sub = path[: t_mfe + 1]
                pre_dd = float(np.max(np.maximum.accumulate(sub) - sub))
            else:
                pre_dd = 0.0

            rec = (name, t0, q, mfe, mae, s0)

            # Black-Swan Shocks: >= 5.5% move in <= 4h or >= 4.0% in 1h (huge tail shock!)
            if (min_4h <= -0.065 or min_1h <= -0.045) and mae <= -0.07:
                pools["5A_BlackSwan_Adverse"].append(rec)
            elif (max_4h >= 0.065 or max_1h >= 0.045) and mfe >= 0.07:
                pools["5B_BlackSwan_Favorable"].append(rec)
            elif mfe >= 0.05 and mae >= -0.025 and pre_dd < 0.022:
                pools["1_Good_Trend"].append(rec)
            elif mfe >= 0.045 and pre_dd >= 0.025 and mae >= -0.04:
                pools["2_Choppy_Winner"].append(rec)
            elif mae <= -0.05 and mfe <= 0.015:
                pools["3_Bad_WrongWay"].append(rec)
            elif mfe <= 0.022 and mae >= -0.022:
                pools["4_Sideways_Chop"].append(rec)

print("\nCandidate pool sizes found across real price history:")
for k, v in pools.items():
    print(f"  {k:24s}: {len(v):5d} candidates")

# Sample exact 500 entries (100, 100, 100, 100, 50, 50), stratified across datasets
rng = np.random.default_rng(2026)
targets = {
    "1_Good_Trend": 100,
    "2_Choppy_Winner": 100,
    "3_Bad_WrongWay": 100,
    "4_Sideways_Chop": 100,
    "5A_BlackSwan_Adverse": 50,
    "5B_BlackSwan_Favorable": 50,
}

sampled = {}
for k, n_need in targets.items():
    pool = pools[k]
    # Balance across datasets so 2021 Crash & 2022 FTX are well represented in Black Swans
    by_ds = {}
    for rec in pool:
        by_ds.setdefault(rec[0], []).append(rec)
    chosen = []
    ds_names = sorted(by_ds.keys())
    per_ds = max(1, n_need // max(len(ds_names), 1))
    rem_pool = []
    for ds in ds_names:
        arr = by_ds[ds]
        idx = rng.permutation(len(arr))
        take = min(per_ds, len(arr))
        for j in idx[:take]:
            chosen.append(arr[j])
        for j in idx[take:]:
            rem_pool.append(arr[j])
    if len(chosen) < n_need and rem_pool:
        idx2 = rng.permutation(len(rem_pool))
        for j in idx2[: n_need - len(chosen)]:
            chosen.append(rem_pool[j])
    sampled[k] = chosen[:n_need]

total_n = sum(len(v) for v in sampled.values())
print(f"\nSampled exact benchmark set: {total_n} trades across 5 archetypes.")


def run_exit_policy(rec, policy: str, cost_bps: float = 10.0) -> tuple[float, float, int]:
    """Run strictly causal exit policy on a single trade over [t0+1 .. t0+HORIZON].
    Returns (gross_log_ret, net_log_ret, bars_held).
    """
    name, t0, q, mfe_ref, mae_ref, s0 = rec
    d = pre[name]
    lr, log_hl, v, vol_med = d["lr"], d["log_hl"], d["v"], d["vol_med"]
    c0 = cost_bps * 1e-4

    pi, m, cttl = 0.0, 0.0, 0
    bh = 0
    for step in range(1, HORIZON + 1):
        t = t0 + step
        sret = q * lr[t]
        pi += sret
        if pi > m:
            m = pi
        bh = step

        if policy == "hold_72h":
            continue
        elif policy == "bracket_25":
            if pi <= -2.5 * s0 or pi >= 2.5 * s0:
                break
        elif policy == "static_30":
            if (m - pi) >= 3.0 * s0:
                break
        elif policy in ("eri_v61_k25", "eri_v61_k30"):
            k_base = 2.5 if policy == "eri_v61_k25" else 3.0
            m_sig = m / s0
            k_eff = max(1.2, k_base - 0.25 * (m_sig - 3.0)) if m_sig > 3.0 else k_base
            if m_sig >= 3.5:
                if (log_hl[t] / s0 >= 1.7) and (v[t] / max(vol_med[t], 1.0) >= 3.0):
                    cttl = 2
            if cttl > 0:
                if k_eff > 1.0:
                    k_eff = 1.0
                cttl -= 1
            if (m - pi) >= k_eff * s0:
                break

    return pi, pi - c0, bh


policies = [
    ("Hold 72h (Passive)",     "hold_72h"),
    ("Bracket +/-2.5s SL/TP",  "bracket_25"),
    ("Static 3.0s Trail",      "static_30"),
    ("ERI v6.1 (k=2.5)",       "eri_v61_k25"),
    ("ERI v6.1 (k=3.0)",       "eri_v61_k30"),
]

# Evaluate per archetype + overall
for arch in list(targets.keys()) + ["ALL_500_TRADES"]:
    recs = [r for v in sampled.values() for r in v] if arch == "ALL_500_TRADES" else sampled[arch]
    avg_mfe = np.mean([r[3] for r in recs]) * 100.0
    avg_mae = np.mean([r[4] for r in recs]) * 100.0
    tot_mfe = np.sum([r[3] for r in recs])
    tot_mae = np.sum([abs(r[4]) for r in recs])

    print(f"\n==================== {arch} (n={len(recs)} | Avg MFE={avg_mfe:+.2f}%, Avg MAE={avg_mae:+.2f}%) ====================")
    hdr = f"{'Exit Policy':24s} | {'Net(bps)':>8s} {'WR%':>5s} | {'MFE Cap%':>8s} {'MAE Saved%':>10s} | {'Worst%':>7s} {'CVaR95%':>7s} {'Hold(h)':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for pname, pid in policies:
        res = [run_exit_policy(r, pid) for r in recs]
        gross = np.array([x[0] for x in res])
        net = np.array([x[1] for x in res])
        bh = np.array([x[2] for x in res])

        # MFE Capture % = sum(gross) / sum(MFE)
        mfe_cap = (np.sum(gross) / max(tot_mfe, 1e-9)) * 100.0
        # MAE Saved % (on loss magnitude relative to peak MAE): 1 - sum(max(0, -gross)) / sum(|MAE|)
        # Also specifically for adverse trades where gross < 0: how much of |MAE| was avoided
        loss_taken = np.sum(np.maximum(0.0, -gross))
        mae_saved = (1.0 - loss_taken / max(tot_mae, 1e-9)) * 100.0

        cvar95 = float(np.mean(np.sort(net)[: max(1, int(len(net) * 0.05))])) * 100.0
        print(
            f"{pname:24s} | {np.mean(net)*1e4:+8.1f} {(net>0).mean()*100:5.1f} "
            f"| {mfe_cap:+7.1f}% {mae_saved:+9.1f}% "
            f"| {np.min(net)*100:+7.2f} {cvar95:+7.2f} {np.mean(bh):7.1f}"
        )
