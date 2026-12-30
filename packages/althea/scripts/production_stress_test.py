"""Fast, Exact 7-Stage Production Robustness & Stress-Test Battery for ERI v6.1.
Uses precomputed strictly-causal, position-invariant rolling regime traces (UKF + PageCUSUM)
so all grid sweeps and 500x permutation tests run in seconds with zero approximation.
"""
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

stage = Path(__file__).resolve().parents[1]
out_dir = Path(__file__).resolve().parents[1] / "data_cache"
sys.path.insert(0, str(stage / "src"))

from althea import (
    ERIConfig,
    ERIEngine,
    TradeState,
    calibrate_cusum,
    compute_metrics,
    ma_crossover_signals,
)

BPY = 365 * 24
CAL_BARS = 24 * 30  # 30-day rolling calibration window


def precompute_trace(df: pd.DataFrame) -> dict:
    """Strictly causal rolling regime trace (position-invariant UKF + PageCUSUM)."""
    o, h, l, c, v = (df[col].to_numpy(dtype=float) for col in ("open", "high", "low", "close", "volume"))
    n = len(df)
    logc = np.log(c)
    lr = np.diff(logc, prepend=logc[0])
    diffs = np.abs(lr)
    ma48 = pd.Series(c).rolling(48).mean().to_numpy()
    vol_med = pd.Series(v).shift(1).rolling(24, min_periods=5).median().bfill().to_numpy()
    entries = ma_crossover_signals(df, fast=12, slow=48).to_numpy()

    er24 = np.zeros(n)
    net24 = np.zeros(n)
    for i in range(24, n):
        nm = logc[i] - logc[i - 24]
        pl = float(np.sum(diffs[i - 23 : i + 1]))
        net24[i] = nm
        er24[i] = abs(nm) / max(pl, 1e-12)

    halt = np.zeros(n, dtype=bool)
    sigma_arr = np.zeros(n, dtype=float)

    def make_eng(w: pd.DataFrame):
        rw = np.log(w["close"]).diff().dropna()
        vcc = float(np.mean(rw.to_numpy() ** 2) * BPY)
        cfg = ERIConfig(
            bars_per_year=BPY, Theta_H=12.0 / BPY, q01=0.005 * BPY, q10=0.005 * BPY,
            cost_bps=10.0, V_bar=vcc, b_bar=math.log(max(vcc, 1e-6)),
        )
        e = ERIEngine(cfg)
        calibrate_cusum(e, w)
        return e, math.sqrt(vcc / BPY)

    eng, cur_sig = make_eng(df.iloc[:CAL_BARS])
    dum = TradeState()
    for t in range(CAL_BARS, n):
        if (t - CAL_BARS) > 0 and (t - CAL_BARS) % CAL_BARS == 0:
            eng, cur_sig = make_eng(df.iloc[t - CAL_BARS : t])
        out = eng.step(float(o[t]), float(h[t]), float(l[t]), float(c[t]), float(c[t - 1]), dum, q_override=0)
        halt[t] = bool(out.halt)
        sigma_arr[t] = cur_sig

    return {
        "index": df.index, "o": o, "h": h, "l": l, "c": c, "v": v, "lr": lr,
        "ma48": ma48, "vol_med": vol_med, "entries": entries,
        "er24": er24, "net24": net24, "halt": halt, "sigma": sigma_arr,
        "log_hl": np.log(np.maximum(h, 1e-9) / np.maximum(l, 1e-9)),
    }


def simulate(
    tr: dict,
    mode: str = "v61",
    max_stretch: float | None = 2.0,
    k_base: float = 2.5,
    use_ratchet: bool = True,
    use_climax: bool = True,
    cost_bps: float = 10.0,
    next_bar_open: bool = False,
    custom_entries: np.ndarray | None = None,
    compute_mfe: bool = True,
) -> dict:
    o, c, v, lr = tr["o"], tr["c"], tr["v"], tr["lr"]
    ma48, vol_med, log_hl = tr["ma48"], tr["vol_med"], tr["log_hl"]
    er24, net24, halt, sigma_arr = tr["er24"], tr["net24"], tr["halt"], tr["sigma"]
    entries = custom_entries if custom_entries is not None else tr["entries"]
    n = len(c)
    c0 = cost_bps * 1e-4

    q, pi, m, bh, t0, cttl = 0, 0.0, 0.0, 0, -1, 0
    tr_sig = sigma_arr[CAL_BARS]
    bar_rets = np.zeros(n, dtype=float)
    trades = []

    for t in range(CAL_BARS, n):
        if mode == "ma_raw":
            if q != 0:
                sret = q * lr[t]
                bar_rets[t] = sret
                pi += sret; m = max(m, pi); bh += 1
                if entries[t] != 0 and int(entries[t]) != q:
                    bar_rets[t] -= c0
                    trades.append((t0, t, q, bh, pi, pi - c0, m, tr_sig))
                    q, pi, m, bh, t0, tr_sig = int(entries[t]), 0.0, 0.0, 0, t, sigma_arr[t]
            elif entries[t] != 0:
                q, pi, m, bh, t0, tr_sig = int(entries[t]), 0.0, 0.0, 0, t, sigma_arr[t]
            continue

        if q != 0:
            sret = q * lr[t]
            bar_rets[t] = sret
            pi += sret
            if pi > m:
                m = pi
            bh += 1

            m_sig = m / tr_sig
            if mode == "static_cusum":
                k_eff = k_base
            else:
                k_eff = max(1.2, k_base - 0.25 * (m_sig - 3.0)) if (use_ratchet and m_sig > 3.0) else k_base

            if use_climax and mode != "static_cusum" and m_sig >= 3.5:
                if (log_hl[t] / tr_sig >= 1.7) and (v[t] / max(vol_med[t], 1.0) >= 3.0):
                    cttl = 2
            if cttl > 0:
                if k_eff > 1.0:
                    k_eff = 1.0
                cttl -= 1

            if (m - pi) >= k_eff * tr_sig:
                exit_slip = 0.0
                if next_bar_open and t + 1 < n:
                    exit_slip = q * math.log(o[t + 1] / c[t])
                gross = pi + exit_slip
                bar_rets[t] += exit_slip - c0
                trades.append((t0, t, q, bh, gross, gross - c0, m, tr_sig))
                q, pi, m, bh, t0, cttl = 0, 0.0, 0.0, 0, -1, 0
        elif entries[t] != 0:
            sig = int(entries[t])
            allow = not halt[t]
            if halt[t] and mode != "static_cusum":
                if er24[t] >= 0.35 and sig * net24[t] > 0.0:
                    allow = True
            if allow and max_stretch is not None and not np.isnan(ma48[t]):
                if (sig * math.log(c[t] / ma48[t]) / sigma_arr[t]) > max_stretch:
                    allow = False
            if allow:
                q, pi, m, bh, t0, cttl, tr_sig = sig, 0.0, 0.0, 0, t, 0, sigma_arr[t]
                if next_bar_open and t + 1 < n:
                    ent_gap = -sig * math.log(o[t + 1] / c[t])
                    pi += ent_gap
                    bar_rets[t] += ent_gap

    if q != 0:
        bar_rets[-1] -= c0
        trades.append((t0, n - 1, q, bh, pi, pi - c0, m, tr_sig))

    tdf = pd.DataFrame(trades, columns=["t0", "t_ex", "q", "bars_held", "gross_log_ret", "net_log_ret", "peak_log_ret", "sigma"])
    s_ret = pd.Series(bar_rets[CAL_BARS:], index=tr["index"][CAL_BARS:])
    met = compute_metrics(s_ret, tdf, BPY)

    cap_all, cap_c = 0.0, 0.0
    if compute_mfe and len(trades) > 0:
        tot_mfe, tot_eri, bc_m, bc_e = 0.0, 0.0, 0.0, 0.0
        for t0_i, tex_i, q_i, _, gr_i, _, _, sg_i in trades:
            end_w = min(max(tex_i + 1, t0_i + 37), n)
            path = q_i * np.log(c[t0_i + 1 : end_w] / c[t0_i])
            if len(path) == 0:
                continue
            mfe = max(0.0, float(np.max(path)))
            t_s = t0_i + 1 + int(np.argmax(path))
            tot_mfe += mfe
            tot_eri += gr_i
            if mfe >= 2.0 * sg_i and tex_i >= t_s:
                bc_m += mfe; bc_e += gr_i
        cap_all = (tot_eri / max(tot_mfe, 1e-9)) * 100.0
        cap_c = (bc_e / max(bc_m, 1e-9)) * 100.0

    return {"met": met, "tdf": tdf, "s_ret": s_ret, "cap_all": cap_all, "cap_c": cap_c}


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def deflated_sharpe(s_ret: pd.Series, n_trials: int = 25) -> tuple[float, float]:
    daily = s_ret.resample("1D").sum().to_numpy(dtype=float)
    T = len(daily)
    sd = float(np.std(daily, ddof=1))
    if T < 10 or sd < 1e-12:
        return 0.0, 0.0
    sr_d = float(np.mean(daily) / sd)
    z = (daily - np.mean(daily)) / sd
    skew, kurt = float(np.mean(z ** 3)), float(np.mean(z ** 4))
    euler = 0.5772156649

    def norm_ppf(p: float) -> float:
        lo, hi = -8.0, 8.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if norm_cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    sr0 = math.sqrt(1.0 / (T - 1)) * (
        (1.0 - euler) * norm_ppf(1.0 - 1.0 / n_trials) + euler * norm_ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    denom = math.sqrt(max((1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d ** 2)) / (T - 1), 1e-12))
    return sr_d * math.sqrt(365.0), norm_cdf((sr_d - sr0) / denom)


# Load cached datasets
df_btc = pd.read_csv(out_dir / "btc_2y_1h.csv", index_col="DateTime", parse_dates=True)
df_eth = pd.read_csv(out_dir / "eth_1y_1h.csv", index_col="DateTime", parse_dates=True)
df_sol = pd.read_csv(out_dir / "sol_1y_1h.csv", index_col="DateTime", parse_dates=True)

for sym, d in [("BTC 2Y", df_btc), ("ETH 1Y", df_eth), ("SOL 1Y", df_sol)]:
    r = np.log(d["close"]).diff().dropna()
    print(f"  {sym}: {len(d):5d} bars | {d.index[0].strftime('%Y-%m-%d')} -> {d.index[-1].strftime('%Y-%m-%d')} | Close {d['close'].iloc[0]:.1f} -> {d['close'].iloc[-1]:.1f} | AnnVol={r.std()*math.sqrt(BPY)*100:.1f}%")

tr_btc = precompute_trace(df_btc)
tr_eth = precompute_trace(df_eth)
tr_sol = precompute_trace(df_sol)

# ==================== STAGE 1: 2-YEAR BTC WALK-FORWARD ====================
print("\n==================== STAGE 1: 2-YEAR BTCUSDT 1h ROLLING WALK-FORWARD (Feb 2025 – Dec 2026) ====================")
s1_configs = [
    ("Baseline MA(12/48) raw",        dict(mode="ma_raw", max_stretch=None)),
    ("Static 2.5s Trail + CUSUM",     dict(mode="static_cusum", max_stretch=None, k_base=2.5, use_ratchet=False, use_climax=False)),
    ("ERI v6.1 (no Stretch)",         dict(mode="v61", max_stretch=None, k_base=2.5, use_ratchet=True, use_climax=True)),
    ("ERI v6.1 + Stretch<=2.0 (k2.5)",dict(mode="v61", max_stretch=2.0, k_base=2.5, use_ratchet=True, use_climax=True)),
    ("ERI v6.1 + Stretch<=2.0 (k3.0)",dict(mode="v61", max_stretch=2.0, k_base=3.0, use_ratchet=True, use_climax=True)),
]
hdr = f"{'Strategy':32s} | {'n':>3s} {'Net%':>7s} {'Sh':>5s} {'DD%':>5s} {'PF':>5s} {'WR%':>5s} | {'CapAll':>6s} {'CapC':>5s} | {'25H1':>6s} {'25H2':>6s} {'26H1':>6s} {'26H2':>6s}"
print(hdr)
print("-" * len(hdr))

res_main = None
for name, kw in s1_configs:
    res = simulate(tr_btc, **kw)
    if name == "ERI v6.1 + Stretch<=2.0 (k2.5)":
        res_main = res
    m, sr = res["met"], res["s_ret"]
    def seg(a, b):
        sub = sr.loc[a:b]
        return (math.exp(sub.sum()) - 1.0) * 100.0 if len(sub) else 0.0
    print(
        f"{name:32s} | {int(m['n_trades']):3d} {m['total_return_pct']:+7.2f} {m['annualized_sharpe']:+5.2f} {m['max_drawdown_pct']:5.2f} "
        f"{m['profit_factor']:5.2f} {m['win_rate_pct']:5.1f} | {res['cap_all']:5.1f}% {res['cap_c']:4.1f}% "
        f"| {seg('2025-02-01','2025-06-30'):+6.1f} {seg('2025-07-01','2025-12-31'):+6.1f} "
        f"{seg('2026-01-01','2026-06-30'):+6.1f} {seg('2026-07-01','2026-12-31'):+6.1f}"
    )

# ==================== STAGE 2: CROSS-ASSET GENERALIZATION ====================
print("\n==================== STAGE 2: CROSS-ASSET GENERALIZATION (ZERO RETUNING, 2026 1Y) ====================")
for sym, tr_a in [("ETHUSDT 1h", tr_eth), ("SOLUSDT 1h", tr_sol)]:
    for lbl, kw in [
        (f"{sym} — MA(12/48) raw",           dict(mode="ma_raw", max_stretch=None)),
        (f"{sym} — ERI v6.1 (no Stretch)",   dict(mode="v61", max_stretch=None, k_base=2.5)),
        (f"{sym} — ERI v6.1 + Stretch<=2.0", dict(mode="v61", max_stretch=2.0, k_base=2.5)),
        (f"{sym} — ERI v6.1 + Str<=2.0 k3.0",dict(mode="v61", max_stretch=2.0, k_base=3.0)),
    ]:
        res = simulate(tr_a, **kw)
        m = res["met"]
        print(f"  {lbl:36s} | n={int(m['n_trades']):3d} Net={m['total_return_pct']:+7.2f}% Sh={m['annualized_sharpe']:+5.2f} DD={m['max_drawdown_pct']:5.2f}% PF={m['profit_factor']:4.2f} WR={m['win_rate_pct']:4.1f}% CapAll={res['cap_all']:5.1f}% CapC={res['cap_c']:4.1f}%")

# ==================== STAGE 3: EXECUTION FRICTION & LATENCY ====================
print("\n==================== STAGE 3: EXECUTION FRICTION & LATENCY STRESS (2Y BTC 1h, k=2.5) ====================")
for bps in [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]:
    rc = simulate(tr_btc, mode="v61", max_stretch=2.0, k_base=2.5, cost_bps=bps, compute_mfe=False)
    m = rc["met"]
    print(f"  Close-fill @ {bps:4.0f} bps | Net={m['total_return_pct']:+7.2f}% Sh={m['annualized_sharpe']:+5.2f} DD={m['max_drawdown_pct']:5.2f}% PF={m['profit_factor']:4.2f}")
rl = simulate(tr_btc, mode="v61", max_stretch=2.0, k_base=2.5, cost_bps=10.0, next_bar_open=True, compute_mfe=False)
ml = rl["met"]
print(f"  Next-Bar Open @ 10 bps | Net={ml['total_return_pct']:+7.2f}% Sh={ml['annualized_sharpe']:+5.2f} DD={ml['max_drawdown_pct']:5.2f}% PF={ml['profit_factor']:4.2f}")

# ==================== STAGE 4: 2D PARAMETER STABILITY SURFACE ====================
print("\n==================== STAGE 4: 2D PARAMETER STABILITY (Sharpe on 2Y BTC 1h, 10 bps) ====================")
k_vals = [2.0, 2.5, 3.0, 3.5]
st_vals = [1.5, 1.8, 2.0, 2.2, 2.5, 3.0, None]
print("  Stretch \\ k_base | " + " | ".join(f"k={k:3.1f}" for k in k_vals))
print("  " + "-" * 48)
pos_cells, tot_cells = 0, 0
for st in st_vals:
    row_s = []
    for kv in k_vals:
        sh = simulate(tr_btc, mode="v61", max_stretch=st, k_base=kv, cost_bps=10.0, compute_mfe=False)["met"]["annualized_sharpe"]
        if st is not None:
            tot_cells += 1
            if sh > 0:
                pos_cells += 1
        row_s.append(f"{sh:+5.2f}")
    lbl = "None (no veto)" if st is None else f"<= {st:3.1f}s       "
    print(f"  {lbl:16s} | " + " | ".join(row_s))
print(f"  Positive-Sharpe cells (with Stretch veto): {pos_cells}/{tot_cells}")

# ==================== STAGE 5: STATISTICAL SIGNIFICANCE ====================
print("\n==================== STAGE 5: STATISTICAL SIGNIFICANCE & OVERFITTING GUARDS (2Y BTC 1h) ====================")
rng = np.random.default_rng(42)
daily_r = res_main["s_ret"].resample("1D").sum().to_numpy(dtype=float)
n_days = len(daily_r)
B, blk = 1000, 7
boot_sh = np.zeros(B)
boot_ret = np.zeros(B)
for b in range(B):
    starts = rng.integers(0, n_days, size=(n_days // blk) + 1)
    idx = np.concatenate([(np.arange(s, s + blk) % n_days) for s in starts])[:n_days]
    samp = daily_r[idx]
    sd = np.std(samp, ddof=1)
    boot_sh[b] = (np.mean(samp) / sd) * math.sqrt(365.0) if sd > 1e-12 else 0.0
    boot_ret[b] = (math.exp(np.sum(samp)) - 1.0) * 100.0

sr_d_ann, dsr_prob = deflated_sharpe(res_main["s_ret"], n_trials=25)
print(f"  Block Bootstrap (1000x, 7d blocks): Sharpe 95% CI = [{np.percentile(boot_sh, 2.5):+.2f}, {np.percentile(boot_sh, 97.5):+.2f}], P(Sharpe > 0) = {np.mean(boot_sh > 0)*100:.1f}%")
print(f"  Block Bootstrap Total Return 95% CI = [{np.percentile(boot_ret, 2.5):+.1f}%, {np.percentile(boot_ret, 97.5):+.1f}%]")
print(f"  Deflated Sharpe Ratio (N_trials=25): Daily-Ann Sharpe = {sr_d_ann:+.2f}, DSR Probability = {dsr_prob*100:.1f}%")

n_obs = int(res_main["met"]["n_trades"])
obs_sh = res_main["met"]["annualized_sharpe"]
n_bars = len(df_btc)
perm_sh = np.zeros(500)
for p_i in range(500):
    rand_ent = np.zeros(n_bars, dtype=int)
    pos = rng.choice(np.arange(CAL_BARS, n_bars - 2), size=min(n_obs * 2, n_bars - CAL_BARS - 5), replace=False)
    rand_ent[pos] = rng.choice([-1, 1], size=len(pos))
    perm_sh[p_i] = simulate(tr_btc, mode="v61", max_stretch=None, k_base=2.5, cost_bps=10.0, custom_entries=rand_ent, compute_mfe=False)["met"]["annualized_sharpe"]
p_val = float(np.mean(perm_sh >= obs_sh))
print(f"  Random-Entry Permutation Test (500x, same ERI v6.1 exit): Null mean Sharpe = {np.mean(perm_sh):+.2f}, Obs = {obs_sh:+.2f}, p-value = {p_val:.3f}")

# ==================== STAGE 6: TAIL RISK, LONG/SHORT & UNDERWATER AUDIT ====================
print("\n==================== STAGE 6: TAIL RISK, LONG/SHORT & UNDERWATER AUDIT (2Y BTC 1h) ====================")
tdf = res_main["tdf"]
pnls = tdf["net_log_ret"].to_numpy() * 100.0
eq = np.exp(np.cumsum(res_main["s_ret"].to_numpy()))
pk = np.maximum.accumulate(eq)
uw = eq < pk
max_uw, cur_uw = 0, 0
for u in uw:
    if u:
        cur_uw += 1
        if cur_uw > max_uw:
            max_uw = cur_uw
    else:
        cur_uw = 0
max_cl, cur_cl = 0, 0
for p in pnls:
    if p <= 0:
        cur_cl += 1
        if cur_cl > max_cl:
            max_cl = cur_cl
    else:
        cur_cl = 0
cvar95 = float(np.mean(np.sort(pnls)[: max(1, int(len(pnls) * 0.05))]))
longs = tdf[tdf["q"] == 1]
shorts = tdf[tdf["q"] == -1]
years = len(res_main["s_ret"]) / BPY
calmar = (res_main["met"]["total_return_pct"] / max(years, 1e-6)) / max(res_main["met"]["max_drawdown_pct"], 1e-6)
print(f"  Expectancy: {np.mean(pnls)*100:+.1f} bps/trade | Median: {np.median(pnls)*100:+.1f} bps | Best: {np.max(pnls):+.2f}% | Worst: {np.min(pnls):+.2f}% | 95% CVaR: {cvar95:+.2f}%")
print(f"  Max Consecutive Losses: {max_cl} | Longest Underwater: {max_uw/24.0:.1f} days | Annualized Calmar: {calmar:.2f}")
print(f"  Longs  (n={len(longs):3d}): Sum={longs['net_log_ret'].sum()*100:+6.2f}%, WR={(longs['net_log_ret']>0).mean()*100:4.1f}%, Avg={longs['net_log_ret'].mean()*1e4:+5.1f} bps")
print(f"  Shorts (n={len(shorts):3d}): Sum={shorts['net_log_ret'].sum()*100:+6.2f}%, WR={(shorts['net_log_ret']>0).mean()*100:4.1f}%, Avg={shorts['net_log_ret'].mean()*1e4:+5.1f} bps")
