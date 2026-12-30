"""Ananke v1.0 Ablation Tournament on locked Lathesis v1.0 (macro_wave, k=6.0) + Althea 4h.

Testbed 1: 8-Coin Universe (2025-2026): BTC, ETH, SOL, BNB, XRP, AVAX, DOGE, LINK
Testbed 2: 3-Coin 6-Year Universe (2021-2026): BTC, ETH, SOL

Strictly causal, 24h slow clock for Ananke state, entry-locked position sizing (zero intrabar rebalancing).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

ROOT = Path("/working_dir/c_f00ee7beca850018/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(ROOT / "lathesis_pkg" / "src"))

from lathesis import LathesisConfig, LathesisModel
from lathesis.features import compute_causal_features, resample_ohlcv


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
        dfs = [load_1h_csv(p) for p in paths]
        df1h = pd.concat(dfs).sort_index()
        df1h = df1h[~df1h.index.duplicated(keep="first")]
        raw_4h[sym] = resample_ohlcv(df1h, "4h")

    common_idx = None
    for df in raw_4h.values():
        common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
    common_idx = common_idx.sort_values()
    return {sym: df.loc[common_idx].copy() for sym, df in raw_4h.items()}


def compute_directed_graph(ret_win: np.ndarray) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Compute strictly causal directed contagion matrix B in [0, 1]^{n x n}.

    B[i, j] measures directed shock transmission j -> i using asymmetric beta * positive corr:
      B[i, j] = tanh( max(0, beta_{j->i}) * max(0, rho_{ij}) ),  B[i, i] = 0.
    Returns: (B, q_mean, q_frac50, v_in) where v_in = L_in^{-1} 1 (main.pdf Thm 2).
    """
    n = ret_win.shape[1]
    cov = np.cov(ret_win, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    var = np.maximum(np.diag(cov), 1e-12)
    std = np.sqrt(var)
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)

    # beta[i, j] = Cov(r_i, r_j) / Var(r_j) = transmission j -> i
    beta = cov / var[None, :]
    raw = np.maximum(0.0, beta) * np.maximum(0.0, corr)
    B = np.tanh(raw)
    np.fill_diagonal(B, 0.0)

    off_mask = ~np.eye(n, dtype=bool)
    q_mean = float(B[off_mask].mean()) if n > 1 else 0.0
    q_frac50 = float((B[off_mask] > 0.50).mean()) if n > 1 else 0.0

    # Thm 2 (main.pdf): L_in = 2*n*I - diag(beta_in) - B^T
    beta_in = B.sum(axis=1)
    L_in = (2.0 * n) * np.eye(n) - np.diag(beta_in) - B.T
    v_in = np.linalg.solve(L_in, np.ones(n))
    return B, q_mean, q_frac50, v_in


def compute_hrp_weights(ret_win: np.ndarray) -> np.ndarray:
    """Standard López de Prado Hierarchical Risk Parity (strictly causal)."""
    n = ret_win.shape[1]
    if n <= 2:
        var = np.maximum(np.var(ret_win, axis=0), 1e-12)
        iv = 1.0 / var
        return iv / iv.sum()

    cov = np.cov(ret_win, rowvar=False)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)
    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(dist, 0.0)
    # Condensed distance matrix
    cond_dist = squareform(0.5 * (dist + dist.T), checks=False)
    link = linkage(cond_dist, method="single")
    order = list(leaves_list(link))

    w = np.ones(n, dtype=float)
    clusters = [order]
    while clusters:
        next_clusters = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            mid = len(cl) // 2
            c1, c2 = cl[:mid], cl[mid:]

            def cl_var(idxs: list[int]) -> float:
                sub = cov[np.ix_(idxs, idxs)]
                iv = 1.0 / np.maximum(np.diag(sub), 1e-12)
                iv = iv / iv.sum()
                return float(iv @ sub @ iv)

            v1, v2 = cl_var(c1), cl_var(c2)
            alpha = 1.0 - v1 / max(v1 + v2, 1e-12)
            w[c1] *= alpha
            w[c2] *= (1.0 - alpha)
            if len(c1) > 1:
                next_clusters.append(c1)
            if len(c2) > 1:
                next_clusters.append(c2)
        clusters = next_clusters
    return w / w.sum()


def precompute_universe(panel_4h: dict[str, pd.DataFrame]) -> dict[str, Any]:
    cfg = LathesisConfig.macro_wave(recommended_althea_k=6.0)
    syms = list(panel_4h.keys())
    idx = panel_4h[syms[0]].index
    n_bars = len(idx)
    n_assets = len(syms)

    feats: dict[str, dict[str, np.ndarray]] = {}
    sigs = np.zeros((n_bars, n_assets), dtype=int)
    lr_mat = np.zeros((n_bars, n_assets), dtype=float)
    o_mat = np.zeros((n_bars, n_assets), dtype=float)
    h_mat = np.zeros((n_bars, n_assets), dtype=float)
    l_mat = np.zeros((n_bars, n_assets), dtype=float)
    c_mat = np.zeros((n_bars, n_assets), dtype=float)
    sig_macro_mat = np.zeros((n_bars, n_assets), dtype=float)
    ann_vol_mat = np.zeros((n_bars, n_assets), dtype=float)

    for j, sym in enumerate(syms):
        model = LathesisModel(cfg, symbol=sym)
        df_m = panel_4h[sym]
        f = compute_causal_features(df_m, cfg)
        feats[sym] = f
        sigs[:, j] = model.signal_series(df_m, already_macro=True).to_numpy()
        lr_mat[:, j] = f["lr"]
        o_mat[:, j] = f["o"]
        h_mat[:, j] = f["h"]
        l_mat[:, j] = f["l"]
        c_mat[:, j] = f["c"]
        sig_macro_mat[:, j] = f["sigma_macro"]
        ann_vol_mat[:, j] = f["ann_vol"]

    # Precompute 24h-clock (every 6 bars) causal graph & HRP states over W=180 (30d)
    W = 180
    B_series = np.zeros((n_bars, n_assets, n_assets), dtype=float)
    q_mean_series = np.zeros(n_bars, dtype=float)
    q_frac50_series = np.zeros(n_bars, dtype=float)
    v_in_series = np.ones((n_bars, n_assets), dtype=float)
    hrp_series = np.full((n_bars, n_assets), 1.0 / n_assets, dtype=float)
    inv_vol_series = np.full((n_bars, n_assets), 1.0 / n_assets, dtype=float)

    cur_B = np.zeros((n_assets, n_assets), dtype=float)
    cur_qm, cur_qf = 0.0, 0.0
    cur_v = np.ones(n_assets, dtype=float)
    cur_hrp = np.full(n_assets, 1.0 / n_assets, dtype=float)
    cur_iv = np.full(n_assets, 1.0 / n_assets, dtype=float)

    for t in range(n_bars):
        if t >= W and (t % 6 == 0):
            win = lr_mat[t - W + 1 : t + 1, :]
            cur_B, cur_qm, cur_qf, cur_v = compute_directed_graph(win)
            cur_hrp = compute_hrp_weights(win)
            stds = np.maximum(np.std(win, axis=0), 1e-6)
            iv = 1.0 / stds
            cur_iv = iv / iv.sum()
        B_series[t] = cur_B
        q_mean_series[t] = cur_qm
        q_frac50_series[t] = cur_qf
        v_in_series[t] = cur_v
        hrp_series[t] = cur_hrp
        inv_vol_series[t] = cur_iv

    return {
        "cfg": cfg,
        "syms": syms,
        "index": idx,
        "n_bars": n_bars,
        "n_assets": n_assets,
        "sigs": sigs,
        "lr": lr_mat,
        "o": o_mat,
        "h": h_mat,
        "l": l_mat,
        "c": c_mat,
        "sigma_macro": sig_macro_mat,
        "ann_vol": ann_vol_mat,
        "B": B_series,
        "q_mean": q_mean_series,
        "q_frac50": q_frac50_series,
        "v_in": v_in_series,
        "hrp": hrp_series,
        "inv_vol": inv_vol_series,
    }


def simulate_ananke(
    uni: dict[str, Any],
    mode: str,
    cost_bps: float = 10.0,
    gamma: float = 2.0,
    delta_bar: float = 1.35,
    alpha_smooth: float = 0.15,
    k_trail: float = 6.0,
    emergency_mult: float = 1.8,
    target_vol: float = 0.35,
    w_min: float = 0.20,
    w_max: float = 1.00,
) -> dict[str, Any]:
    """Run coupled Lathesis v1.0 + Althea 4h + Ananke allocator simulation.

    Strict invariants:
      - Ananke updates budgets on 24h slow clock (every 6 bars) with EWMA damping alpha_smooth.
      - Entry-locked sizing: once Althea opens a trade, position size is NEVER rebalanced mid-trade.
      - Portfolio bar return = sum_i w_pos[i] * r_i (where sum_i B_i <= 1.0 in normal regime).
    """
    n_bars = uni["n_bars"]
    n = uni["n_assets"]
    start = uni["cfg"].warmup_bars
    c0 = cost_bps * 1e-4

    sigs = uni["sigs"]
    lr = uni["lr"]
    h_arr = uni["h"]
    l_arr = uni["l"]
    c_arr = uni["c"]
    sigma_arr = uni["sigma_macro"]
    ann_vol = uni["ann_vol"]
    B_arr = uni["B"]
    q_mean = uni["q_mean"]
    v_in_arr = uni["v_in"]
    hrp_arr = uni["hrp"]
    iv_arr = uni["inv_vol"]

    # Per-asset trade state (Althea 4h)
    pos_side = np.zeros(n, dtype=int)
    pos_pi = np.zeros(n, dtype=float)
    pos_m = np.zeros(n, dtype=float)
    pos_bh = np.zeros(n, dtype=int)
    pos_entry_px = np.zeros(n, dtype=float)
    pos_tr_sig = np.zeros(n, dtype=float)
    pos_w = np.zeros(n, dtype=float)  # Portfolio-level locked weight

    # Ananke slow-clock state
    w_alloc = np.full(n, 1.0 / n, dtype=float)
    r_tot = 1.0

    # Portfolio equity tracker (for causal realized DD brake)
    cum_log_eq = 0.0
    peak_log_eq = 0.0
    port_rets = np.zeros(n_bars, dtype=float)
    gross_exp = np.zeros(n_bars, dtype=float)

    n_trades = 0
    n_signals_flat = 0
    n_rejected = 0

    for t in range(start, n_bars):
        # 1. Update 24h slow-clock Ananke allocation weights & global risk budget
        if t % 6 == 0:
            if mode == "A0_EqualWeight":
                w_target = np.full(n, 1.0 / n)
                r_tot = 1.0
            elif mode == "A1_InverseVol":
                w_target = iv_arr[t]
                r_tot = 1.0
            elif mode == "A2_HRP":
                w_target = hrp_arr[t]
                r_tot = 1.0
            elif mode in ("A3a_Lin_Weight", "A3b_Lin_R1Brake", "A6_Combined"):
                v_t = np.maximum(v_in_arr[t], 1e-6)
                # Combine inverse-vol and directed vulnerability penalty v^{-gamma}
                raw_w = iv_arr[t] * (v_t ** (-gamma))
                w_target = raw_w / raw_w.sum()
                if mode == "A3a_Lin_Weight":
                    r_tot = 1.0
                else:
                    # R1 phase brake when q_mean > 0.50
                    excess_q = max(0.0, float(q_mean[t]) - 0.50)
                    r_q = float(np.clip(1.0 - 2.0 * excess_q, 0.35, 1.0))
                    if mode == "A6_Combined":
                        cur_dd = 1.0 - math.exp(cum_log_eq - peak_log_eq)
                        r_dd = float(np.clip(1.0 - max(0.0, cur_dd - 0.05) / 0.15 * 0.65, 0.35, 1.0))
                        r_tot = min(r_q, r_dd)
                    else:
                        r_tot = r_q
            elif mode == "A4_ClusterHeat":
                w_target = np.full(n, 1.0 / n)
                r_tot = 1.0
            elif mode == "A5_DDBrake":
                w_target = np.full(n, 1.0 / n)
                cur_dd = 1.0 - math.exp(cum_log_eq - peak_log_eq)
                r_tot = float(np.clip(1.0 - max(0.0, cur_dd - 0.05) / 0.15 * 0.65, 0.35, 1.0))
            else:
                raise ValueError(f"Unknown mode: {mode}")

            w_alloc = (1.0 - alpha_smooth) * w_alloc + alpha_smooth * w_target
            w_alloc = w_alloc / w_alloc.sum()

        # 2. Mark-to-market & Althea 4h exit check for open positions
        bar_r = 0.0
        for i in range(n):
            q = pos_side[i]
            if q != 0:
                sret = q * float(lr[t, i])
                bar_r += pos_w[i] * sret
                pos_pi[i] += sret
                if pos_pi[i] > pos_m[i]:
                    pos_m[i] = pos_pi[i]
                pos_bh[i] += 1

                worst_px = float(l_arr[t, i]) if q == 1 else float(h_arr[t, i])
                worst_pi = q * math.log(max(worst_px, 1e-12) / max(pos_entry_px[i], 1e-12))
                exit_now = False
                if (pos_m[i] - worst_pi) >= (k_trail * emergency_mult) * pos_tr_sig[i]:
                    stop_pi = pos_m[i] - (k_trail * emergency_mult) * pos_tr_sig[i]
                    prev_pi = pos_pi[i] - sret
                    bar_r += pos_w[i] * ((stop_pi - prev_pi) - sret)
                    pos_pi[i] = stop_pi
                    exit_now = True
                elif (pos_m[i] - pos_pi[i]) >= k_trail * pos_tr_sig[i]:
                    exit_now = True

                if exit_now:
                    bar_r -= pos_w[i] * c0
                    n_trades += 1
                    pos_side[i] = 0
                    pos_pi[i] = 0.0
                    pos_m[i] = 0.0
                    pos_bh[i] = 0
                    pos_entry_px[i] = 0.0
                    pos_tr_sig[i] = 0.0
                    pos_w[i] = 0.0

        # 3. Evaluate new Lathesis EntrySignals for flat assets (with optional Eq.1 Cluster Heat Gate)
        for i in range(n):
            if pos_side[i] == 0 and sigs[t, i] != 0 and not math.isnan(sigma_arr[t, i]):
                n_signals_flat += 1
                cand_side = int(sigs[t, i])
                admitted = True

                if mode in ("A4_ClusterHeat", "A6_Combined"):
                    B_t = B_arr[t]
                    # Compute local heat field phi_{t-}(j) from currently open same-side positions
                    # Scale pos_w by n so heat is O(1) independent of universe size n
                    phi = np.zeros(n, dtype=float)
                    for k in range(n):
                        if pos_side[k] != 0 and (pos_side[k] * cand_side > 0):
                            r_k = pos_w[k] * n
                            # Self-contribution + directed contagion from k to j
                            phi[k] += r_k
                            phi += B_t[:, k] * r_k
                    # Neighborhood S_i: asset i + strongly coupled neighbors
                    nb = [i] + [j for j in range(n) if j != i and (B_t[i, j] > 0.35 or B_t[j, i] > 0.35)]
                    lhs = float(np.mean(np.exp(phi[nb])))
                    gamma_ref = float(np.mean(phi))
                    rhs = delta_bar * math.exp(gamma_ref)
                    if lhs > rhs:
                        admitted = False
                        n_rejected += 1

                if admitted:
                    w_vt = float(np.clip(target_vol / max(float(ann_vol[t, i]), 1e-6), w_min, w_max))
                    pos_side[i] = cand_side
                    pos_pi[i] = 0.0
                    pos_m[i] = 0.0
                    pos_bh[i] = 0
                    pos_entry_px[i] = float(c_arr[t, i])
                    pos_tr_sig[i] = float(sigma_arr[t, i])
                    pos_w[i] = (r_tot * float(w_alloc[i])) * w_vt

        port_rets[t] = bar_r
        gross_exp[t] = float(np.sum(pos_w))
        cum_log_eq += bar_r
        if cum_log_eq > peak_log_eq:
            peak_log_eq = cum_log_eq

    # Close remaining positions at end of data
    for i in range(n):
        if pos_side[i] != 0:
            port_rets[-1] -= pos_w[i] * c0
            n_trades += 1

    # Compute metrics over active window [start:]
    r = port_rets[start:]
    idx_active = uni["index"][start:]
    eq = np.exp(np.cumsum(r))
    net_ret = float(eq[-1] - 1.0)
    years = len(r) / 2190.0
    cagr = float(eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    vol_ann = float(np.std(r) * math.sqrt(2190.0))
    sharpe = float((np.mean(r) / max(np.std(r), 1e-12)) * math.sqrt(2190.0))
    downside = r[r < 0]
    sortino = float((np.mean(r) / max(np.std(downside), 1e-12)) * math.sqrt(2190.0)) if len(downside) > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    dd = 1.0 - eq / peak
    max_dd = float(np.max(dd))
    calmar = cagr / max(max_dd, 1e-6)

    # Yearly breakdown
    s_r = pd.Series(r, index=idx_active)
    yearly = {}
    for yr, grp in s_r.groupby(s_r.index.year):
        yearly[int(yr)] = float(np.exp(grp.sum()) - 1.0)

    return {
        "mode": mode,
        "net_pct": net_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "vol_pct": vol_ann * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd_pct": max_dd * 100.0,
        "calmar": calmar,
        "trades": n_trades,
        "rej_pct": (100.0 * n_rejected / max(n_signals_flat, 1)),
        "avg_exp_pct": float(np.mean(gross_exp[start:])) * 100.0,
        "yearly": yearly,
    }


def print_diagnostics(name: str, uni: dict[str, Any]) -> None:
    start = uni["cfg"].warmup_bars
    qm = uni["q_mean"][start:]
    qf = uni["q_frac50"][start:]
    vin = uni["v_in"][start:]
    syms = uni["syms"]
    print(f"\n=== DIAGNOSTICS: {name} ({len(syms)} coins, {len(qm)} active 4h bars) ===")
    print(
        f"q_mean(t): min={qm.min():.3f}, p25={np.percentile(qm,25):.3f}, "
        f"median={np.median(qm):.3f}, p75={np.percentile(qm,75):.3f}, "
        f"p90={np.percentile(qm,90):.3f}, max={qm.max():.3f}, "
        f"pct(q>0.50)={100*(qm>0.50).mean():.1f}%"
    )
    print(
        f"q_frac(B>0.5): median={np.median(qf):.3f}, p90={np.percentile(qf,90):.3f}, "
        f"pct(>0.50)={100*(qf>0.50).mean():.1f}%"
    )
    mean_v = vin.mean(axis=0)
    # Normalize relative to BTC (index 0)
    rel_v = mean_v / mean_v[0]
    parts = [f"{s}: v={mean_v[i]:.4f} (x{rel_v[i]:.2f})" for i, s in enumerate(syms)]
    print("Mean L_in^-1 * 1 vulnerability:", " | ".join(parts))


def run_suite(name: str, uni: dict[str, Any], show_yearly: bool = False) -> None:
    print_diagnostics(name, uni)
    modes = [
        ("A0_EqualWeight", {}),
        ("A1_InverseVol", {}),
        ("A2_HRP", {}),
        ("A3a_Lin_Weight", {"gamma": 2.0}),
        ("A3b_Lin_R1Brake", {"gamma": 2.0}),
        ("A4_ClusterHeat", {"delta_bar": 1.35}),
        ("A5_DDBrake", {}),
        ("A6_Combined", {"gamma": 2.0, "delta_bar": 1.35}),
    ]
    for cost in (10.0, 20.0):
        print(f"\n--- {name} | Cost = {cost:.0f} bps RT ---")
        hdr = f"{'Allocator':<18s} {'Net%':>7s} {'CAGR%':>7s} {'Vol%':>6s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Calmar':>7s} {'Trd':>5s} {'Rej%':>6s} {'Exp%':>6s}"
        if show_yearly and cost == 10.0:
            hdr += " | Yearly"
        print(hdr)
        print("-" * len(hdr))
        for m, kw in modes:
            res = simulate_ananke(uni, m, cost_bps=cost, **kw)
            line = (
                f"{m:<18s} {res['net_pct']:+7.1f} {res['cagr_pct']:+7.1f} {res['vol_pct']:6.1f} "
                f"{res['sharpe']:+7.2f} {res['max_dd_pct']:7.1f} {res['calmar']:7.2f} "
                f"{res['trades']:5d} {res['rej_pct']:5.1f}% {res['avg_exp_pct']:5.1f}%"
            )
            if show_yearly and cost == 10.0:
                ystr = " ".join(f"{yr}:{val*100:+.0f}%" for yr, val in sorted(res["yearly"].items()))
                line += f" | {ystr}"
            print(line)

    # Freezing vs Avalanche sweep for EJP Eq. 1
    print(f"\n--- {name} | EJP Eq.1 Freezing-vs-Avalanche Sweep (10 bps RT) ---")
    print(f"{'delta_bar':>10s} {'Net%':>7s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Calmar':>7s} {'Trd':>5s} {'Rej%':>6s} {'Exp%':>6s}")
    for dbar in (1.05, 1.15, 1.25, 1.35, 1.50, 1.75, 2.20, 5.00):
        res = simulate_ananke(uni, "A4_ClusterHeat", cost_bps=10.0, delta_bar=dbar)
        print(
            f"{dbar:10.2f} {res['net_pct']:+7.1f} {res['sharpe']:+7.2f} {res['max_dd_pct']:7.1f} "
            f"{res['calmar']:7.2f} {res['trades']:5d} {res['rej_pct']:5.1f}% {res['avg_exp_pct']:5.1f}%"
        )

    # Gamma sensitivity sweep for L_in Vulnerability
    print(f"\n--- {name} | L_in Vulnerability gamma Sweep (10 bps RT, no brake) ---")
    print(f"{'gamma':>10s} {'Net%':>7s} {'Sharpe':>7s} {'MaxDD%':>7s} {'Calmar':>7s}")
    for g in (0.0, 1.0, 2.0, 4.0, 8.0):
        res = simulate_ananke(uni, "A3a_Lin_Weight", cost_bps=10.0, gamma=g)
        print(f"{g:10.1f} {res['net_pct']:+7.1f} {res['sharpe']:+7.2f} {res['max_dd_pct']:7.1f} {res['calmar']:7.2f}")


def main() -> None:
    panel_8c = load_panel_4h({
        "BTC": [ROOT / "btc_2y_1h.csv"],
        "ETH": [ROOT / "eth_2y_1h.csv"],
        "SOL": [ROOT / "sol_2y_1h.csv"],
        "BNB": [ROOT / "bnb_2y_1h.csv"],
        "XRP": [ROOT / "xrp_2y_1h.csv"],
        "AVAX": [ROOT / "avax_2y_1h.csv"],
        "DOGE": [ROOT / "doge_2y_1h.csv"],
        "LINK": [ROOT / "link_2y_1h.csv"],
    })
    uni_8c = precompute_universe(panel_8c)
    run_suite("TESTBED 1: 8-COIN UNIVERSE (2025-2026)", uni_8c, show_yearly=True)

    panel_3c6y = load_panel_4h({
        "BTC": [ROOT / "btc_4y_21_24_1h.csv", ROOT / "btc_2y_1h.csv"],
        "ETH": [ROOT / "eth_4y_21_24_1h.csv", ROOT / "eth_2y_1h.csv"],
        "SOL": [ROOT / "sol_4y_21_24_1h.csv", ROOT / "sol_2y_1h.csv"],
    })
    uni_3c6y = precompute_universe(panel_3c6y)
    run_suite("TESTBED 2: 3-COIN 6-YEAR UNIVERSE (2021-2026)", uni_3c6y, show_yearly=True)


if __name__ == "__main__":
    main()
