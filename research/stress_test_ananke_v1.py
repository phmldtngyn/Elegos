"""5-Stage Stress Test for Ananke v1 Candidates (R1 Phase Brake vs R1 + EJP Eq.1).

Stage 1: Execution Friction & Latency (Close vs Next-Bar Open; 10, 20, 30 bps RT)
Stage 2: 2D Parameter Plateau (q_thresh x r_min) for Pure R1 Phase Brake
Stage 3: Fine Plateau Check for EJP Eq.1 Cluster Heat Cap (standalone & coupled with R1)
Stage 4: Historical Crash & Drawdown Protection (2021 Crash, 2022 Terra/FTX, Q1 2025 Flush, Worst DDs)
Stage 5: 1,000x Paired 7-Day Block Bootstrap Significance vs Equal-Weight Baseline
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/working_dir/c_f00ee7beca850018/artifacts/file_generation/ttl=63d/intermediate")
sys.path.insert(0, str(ROOT))
import tournament_ananke_v1 as T


def simulate_ananke_stress(
    uni: dict[str, Any],
    use_r1: bool = False,
    q_thresh: float = 0.50,
    q_ceil: float = 0.65,
    r_min: float = 0.50,
    use_eq1: bool = False,
    heat_cap: float = 4.0,
    cost_bps: float = 10.0,
    next_bar_open: bool = False,
    k_trail: float = 6.0,
    emergency_mult: float = 1.8,
    target_vol: float = 0.35,
    w_min: float = 0.20,
    w_max: float = 1.00,
) -> dict[str, Any]:
    """Strictly causal Ananke v1 simulator supporting both Close-fill and Next-Bar Open."""
    n_bars, n = uni["n_bars"], uni["n_assets"]
    start = uni["cfg"].warmup_bars
    c0 = cost_bps * 1e-4

    sigs = uni["sigs"]
    lr = uni["lr"]
    o_arr = uni["o"]
    h_arr = uni["h"]
    l_arr = uni["l"]
    c_arr = uni["c"]
    sigma_arr = uni["sigma_macro"]
    ann_vol = uni["ann_vol"]
    B_arr = uni["B"]
    q_mean = uni["q_mean"]

    pos_side = np.zeros(n, dtype=int)
    pos_pi = np.zeros(n, dtype=float)
    pos_m = np.zeros(n, dtype=float)
    pos_bh = np.zeros(n, dtype=int)
    pos_entry_px = np.zeros(n, dtype=float)
    pos_tr_sig = np.zeros(n, dtype=float)
    pos_w = np.zeros(n, dtype=float)
    pending = np.zeros(n, dtype=int)

    r_tot = 1.0
    port_rets = np.zeros(n_bars, dtype=float)
    gross_exp = np.zeros(n_bars, dtype=float)
    n_trades = n_sig = n_rej = 0

    for t in range(start, n_bars):
        # Update 24h slow-clock R1 Phase Brake (strictly causal using q_mean[t])
        if t % 6 == 0:
            if use_r1:
                ex = max(0.0, float(q_mean[t]) - q_thresh)
                r_tot = float(np.clip(1.0 - ex / max(q_ceil - q_thresh, 0.05) * (1.0 - r_min), r_min, 1.0))
            else:
                r_tot = 1.0

        bar_r = 0.0
        just_opened = np.zeros(n, dtype=bool)
        # 1. Execute pending Next-Bar Open entries using strictly t-1 state
        if next_bar_open:
            r_tot_prev = r_tot
            if t % 6 == 0 and t > start and use_r1:
                # Use previous bar's causal r_tot for entries decided at bar t-1 close
                ex_prev = max(0.0, float(q_mean[t - 1]) - q_thresh)
                r_tot_prev = float(np.clip(1.0 - ex_prev / max(q_ceil - q_thresh, 0.05) * (1.0 - r_min), r_min, 1.0))
            for i in range(n):
                if pending[i] != 0 and pos_side[i] == 0:
                    cand = int(pending[i])
                    pending[i] = 0
                    n_sig += 1
                    admitted = True
                    if use_eq1:
                        B_prev = B_arr[t - 1]
                        phi = np.zeros(n, dtype=float)
                        for k in range(n):
                            if pos_side[k] != 0 and (pos_side[k] * cand > 0):
                                r_k = pos_w[k] * n
                                phi[k] += r_k
                                phi += B_prev[:, k] * r_k
                        if math.exp(phi[i]) > heat_cap:
                            admitted = False
                            n_rej += 1
                    if admitted:
                        w_vt = float(np.clip(target_vol / max(float(ann_vol[t - 1, i]), 1e-6), w_min, w_max))
                        pos_side[i] = cand
                        pos_pi[i] = 0.0
                        pos_m[i] = 0.0
                        pos_bh[i] = 0
                        pos_entry_px[i] = float(o_arr[t, i])
                        pos_tr_sig[i] = float(sigma_arr[t - 1, i])
                        pos_w[i] = (r_tot_prev / n) * w_vt

                        sret = cand * math.log(max(float(c_arr[t, i]), 1e-12) / max(pos_entry_px[i], 1e-12))
                        bar_r += pos_w[i] * sret
                        pos_pi[i] += sret
                        pos_m[i] = max(pos_m[i], pos_pi[i])
                        pos_bh[i] = 1
                        just_opened[i] = True

        # 2. Mark-to-market & Althea exit checks
        for i in range(n):
            q = pos_side[i]
            if q == 0:
                continue
            if not just_opened[i]:
                sret = q * float(lr[t, i])
                bar_r += pos_w[i] * sret
                pos_pi[i] += sret
                if pos_pi[i] > pos_m[i]:
                    pos_m[i] = pos_pi[i]
                pos_bh[i] += 1
            else:
                sret = q * math.log(max(float(c_arr[t, i]), 1e-12) / max(pos_entry_px[i], 1e-12))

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
                pos_pi[i] = pos_m[i] = pos_w[i] = 0.0
                pos_bh[i] = 0

        # 3. New signals at bar t close
        for i in range(n):
            if pos_side[i] == 0 and sigs[t, i] != 0 and not math.isnan(sigma_arr[t, i]):
                if next_bar_open:
                    pending[i] = int(sigs[t, i])
                else:
                    cand = int(sigs[t, i])
                    n_sig += 1
                    admitted = True
                    if use_eq1:
                        B_t = B_arr[t]
                        phi = np.zeros(n, dtype=float)
                        for k in range(n):
                            if pos_side[k] != 0 and (pos_side[k] * cand > 0):
                                r_k = pos_w[k] * n
                                phi[k] += r_k
                                phi += B_t[:, k] * r_k
                        if math.exp(phi[i]) > heat_cap:
                            admitted = False
                            n_rej += 1
                    if admitted:
                        w_vt = float(np.clip(target_vol / max(float(ann_vol[t, i]), 1e-6), w_min, w_max))
                        pos_side[i] = cand
                        pos_pi[i] = 0.0
                        pos_m[i] = 0.0
                        pos_bh[i] = 0
                        pos_entry_px[i] = float(c_arr[t, i])
                        pos_tr_sig[i] = float(sigma_arr[t, i])
                        pos_w[i] = (r_tot / n) * w_vt

        port_rets[t] = bar_r
        gross_exp[t] = float(np.sum(pos_w))

    for i in range(n):
        if pos_side[i] != 0:
            port_rets[-1] -= pos_w[i] * c0
            n_trades += 1

    r = port_rets[start:]
    idx = uni["index"][start:]
    eq = np.exp(np.cumsum(r))
    net = (eq[-1] - 1.0) * 100.0
    yrs = len(r) / 2190.0
    cagr = (eq[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    vol = float(np.std(r) * math.sqrt(2190.0) * 100.0)
    sh = float((np.mean(r) / max(np.std(r), 1e-12)) * math.sqrt(2190.0))
    dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
    cal = cagr / max(dd, 1e-6)
    return {
        "net": net, "cagr": cagr, "vol": vol, "sharpe": sh, "dd": dd, "calmar": cal,
        "trades": n_trades, "rej_pct": 100.0 * n_rej / max(n_sig, 1),
        "exp": float(np.mean(gross_exp[start:])) * 100.0,
        "r": r, "index": idx,
    }


def metrics_on_slice(r_series: pd.Series, q_series: pd.Series, t0: str, t1: str) -> tuple[float, float, float]:
    sub = r_series.loc[t0:t1]
    qsub = q_series.loc[t0:t1]
    if len(sub) == 0:
        return 0.0, 0.0, 0.0
    eq = np.exp(np.cumsum(sub.to_numpy()))
    ret = (eq[-1] - 1.0) * 100.0
    dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
    return ret, dd, float(qsub.mean())


def block_bootstrap(r_base: np.ndarray, r_cand: np.ndarray, block: int = 42, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(r_base)
    n_blocks = (n + block - 1) // block
    max_start = n - block
    d_dd = np.empty(n_boot)
    d_cal = np.empty(n_boot)
    d_sh = np.empty(n_boot)

    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        rb, rc = r_base[idx], r_cand[idx]

        def calc(rr: np.ndarray) -> tuple[float, float, float]:
            eq = np.exp(np.cumsum(rr))
            yrs = len(rr) / 2190.0
            cagr = (eq[-1] ** (1.0 / yrs) - 1.0) * 100.0
            sh = (np.mean(rr) / max(np.std(rr), 1e-12)) * math.sqrt(2190.0)
            dd = float(np.max(1.0 - eq / np.maximum.accumulate(eq)) * 100.0)
            return dd, cagr / max(dd, 1e-6), sh

        dd_b, cal_b, sh_b = calc(rb)
        dd_c, cal_c, sh_c = calc(rc)
        d_dd[b] = dd_c - dd_b
        d_cal[b] = cal_c - cal_b
        d_sh[b] = sh_c - sh_b

    return {
        "p_dd_better": float((d_dd < 0).mean() * 100.0),
        "p_cal_better": float((d_cal > 0).mean() * 100.0),
        "p_sh_better": float((d_sh > 0).mean() * 100.0),
        "med_d_dd": float(np.median(d_dd)),
        "med_d_cal": float(np.median(d_cal)),
        "med_d_sh": float(np.median(d_sh)),
    }


def main() -> None:
    panel_8c = T.load_panel_4h({k: [ROOT / f"{k.lower()}_2y_1h.csv"] for k in ["BTC","ETH","SOL","BNB","XRP","AVAX","DOGE","LINK"]})
    uni_8c = T.precompute_universe(panel_8c)

    panel_3c = T.load_panel_4h({
        "BTC": [ROOT / "btc_4y_21_24_1h.csv", ROOT / "btc_2y_1h.csv"],
        "ETH": [ROOT / "eth_4y_21_24_1h.csv", ROOT / "eth_2y_1h.csv"],
        "SOL": [ROOT / "sol_4y_21_24_1h.csv", ROOT / "sol_2y_1h.csv"],
    })
    uni_3c = T.precompute_universe(panel_3c)

    candidates = [
        ("Baseline (EW VT)",       dict(use_r1=False, use_eq1=False)),
        ("Ananke-R1 (q>0.50)",     dict(use_r1=True, q_thresh=0.50, r_min=0.50, use_eq1=False)),
        ("Ananke-R1 (q>0.55)",     dict(use_r1=True, q_thresh=0.55, r_min=0.50, use_eq1=False)),
        ("Eq1_Only (cap=4.0)",     dict(use_r1=False, use_eq1=True, heat_cap=4.0)),
        ("Ananke-R1+Eq1 (0.50,4)", dict(use_r1=True, q_thresh=0.50, r_min=0.50, use_eq1=True, heat_cap=4.0)),
    ]

    # STAGE 1: Friction & Next-Bar Open
    print("==========================================================================")
    print("STAGE 1: EXECUTION FRICTION & NEXT-BAR OPEN STRESS")
    print("==========================================================================")
    for tname, uni in [("8-COIN (2025-2026)", uni_8c), ("3-COIN 6Y (2021-2026)", uni_3c)]:
        print(f"\n--- {tname} ---")
        print(f"{'Candidate':<24s} | {'Close 10b (Sh/DD/Cal)':<23s} | {'NBO 10b (Net/Sh/DD/Cal)':<28s} | {'NBO 20b (Sh/DD/Cal)':<21s} | {'NBO 30b (Sh/Cal)':<16s}")
        for cname, kw in candidates:
            c10 = simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=False, **kw)
            n10 = simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=True, **kw)
            n20 = simulate_ananke_stress(uni, cost_bps=20.0, next_bar_open=True, **kw)
            n30 = simulate_ananke_stress(uni, cost_bps=30.0, next_bar_open=True, **kw)
            s_c10 = f"{c10['sharpe']:+.2f}/{c10['dd']:4.1f}%/{c10['calmar']:.2f}"
            s_n10 = f"{n10['net']:+6.1f}%/{n10['sharpe']:+.2f}/{n10['dd']:4.1f}%/{n10['calmar']:.2f}"
            s_n20 = f"{n20['sharpe']:+.2f}/{n20['dd']:4.1f}%/{n20['calmar']:.2f}"
            s_n30 = f"{n30['sharpe']:+.2f}/{n30['calmar']:.2f}"
            print(f"{cname:<24s} | {s_c10:<23s} | {s_n10:<28s} | {s_n20:<21s} | {s_n30:<16s}")

    # STAGE 2: 2D Parameter Plateau (q_thresh x r_min) at Next-Bar Open, 10 bps
    print("\n==========================================================================")
    print("STAGE 2: 2D PARAMETER PLATEAU FOR PURE R1 (q_thresh x r_min, NBO 10 bps)")
    print("==========================================================================")
    q_grid = [0.45, 0.48, 0.50, 0.52, 0.55, 0.58]
    r_grid = [0.35, 0.45, 0.50, 0.60, 0.70]
    for tname, uni in [("8-COIN (2025-2026)", uni_8c), ("3-COIN 6Y (2021-2026)", uni_3c)]:
        base = simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=True)
        print(f"\n--- {tname} | Baseline NBO Calmar={base['calmar']:.2f}, MaxDD={base['dd']:.1f}% ---")
        hdr = f"{'q / r_min':<10s}" + "".join(f"{r:>12.2f}" for r in r_grid)
        print(hdr)
        beat = 0
        total = 0
        cals = []
        for qt in q_grid:
            row = f"{qt:<10.2f}"
            for rm in r_grid:
                res = simulate_ananke_stress(uni, use_r1=True, q_thresh=qt, r_min=rm, cost_bps=10.0, next_bar_open=True)
                row += f"  {res['calmar']:.2f}({res['dd']:4.1f})"
                total += 1
                cals.append(res["calmar"])
                if res["calmar"] > base["calmar"]:
                    beat += 1
            print(row)
        print(f"Plateau summary: {beat}/{total} cells ({100*beat/total:.0f}%) beat Baseline Calmar | mean={np.mean(cals):.2f}, std={np.std(cals):.3f}")

    # STAGE 3: Fine Plateau Check for EJP Eq.1 Cap
    print("\n==========================================================================")
    print("STAGE 3: EJP EQ.1 CAP PLATEAU (NBO 10 bps)")
    print("==========================================================================")
    caps = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0]
    for tname, uni in [("8-COIN (2025-2026)", uni_8c), ("3-COIN 6Y (2021-2026)", uni_3c)]:
        print(f"\n--- {tname} ---")
        print(f"{'cap':>6s} | {'Eq1 Only (Net/Sh/DD/Cal/Rej)':<34s} | {'R1(0.50)+Eq1 (Net/Sh/DD/Cal/Rej)':<34s}")
        for cap in caps:
            e1 = simulate_ananke_stress(uni, use_r1=False, use_eq1=True, heat_cap=cap, cost_bps=10.0, next_bar_open=True)
            re = simulate_ananke_stress(uni, use_r1=True, q_thresh=0.50, r_min=0.50, use_eq1=True, heat_cap=cap, cost_bps=10.0, next_bar_open=True)
            s1 = f"{e1['net']:+6.1f}%/{e1['sharpe']:+.2f}/{e1['dd']:4.1f}%/{e1['calmar']:.2f}/{e1['rej_pct']:4.1f}%"
            s2 = f"{re['net']:+6.1f}%/{re['sharpe']:+.2f}/{re['dd']:4.1f}%/{re['calmar']:.2f}/{re['rej_pct']:4.1f}%"
            print(f"{cap:6.1f} | {s1:<34s} | {s2:<34s}")

    # STAGE 4: Black-Swan / Crash Protection
    print("\n==========================================================================")
    print("STAGE 4: HISTORICAL CRASH DRAWDOWN PROTECTION (NBO 10 bps)")
    print("==========================================================================")
    start_3 = uni_3c["cfg"].warmup_bars
    q3 = pd.Series(uni_3c["q_mean"][start_3:], index=uni_3c["index"][start_3:])
    start_8 = uni_8c["cfg"].warmup_bars
    q8 = pd.Series(uni_8c["q_mean"][start_8:], index=uni_8c["index"][start_8:])

    windows_3c = [
        ("2021 China/May Crash", "2021-05-01", "2021-07-31"),
        ("2022 Terra/3AC/FTX",   "2022-05-01", "2022-12-31"),
        ("2024 Chop/Pullback",   "2024-03-15", "2024-09-15"),
    ]
    windows_8c = [
        ("Q1 2025 Alt Flush",    "2025-02-01", "2025-04-30"),
        ("2025 Full Year",       "2025-01-01", "2025-12-31"),
        ("2026 Full Year",       "2026-01-01", "2026-12-31"),
    ]

    for label, uni, qser, wins in [
        ("3-COIN 6Y CRASH SLICES", uni_3c, q3, windows_3c),
        ("8-COIN CRASH SLICES",    uni_8c, q8, windows_8c),
    ]:
        print(f"\n--- {label} ---")
        res_map = {cname: simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=True, **kw) for cname, kw in candidates}
        for wname, t0, t1 in wins:
            _, _, qavg = metrics_on_slice(pd.Series(res_map["Baseline (EW VT)"]["r"], index=uni["index"][uni["cfg"].warmup_bars:]), qser, t0, t1)
            print(f"  Window: {wname} ({t0}..{t1}) | mean q(t) = {qavg:.3f}")
            for cname, _ in candidates:
                rs = pd.Series(res_map[cname]["r"], index=uni["index"][uni["cfg"].warmup_bars:])
                ret, dd, _ = metrics_on_slice(rs, qser, t0, t1)
                print(f"    {cname:<24s}: Ret={ret:+6.1f}%  MaxDD={dd:5.1f}%")

    # STAGE 5: 1,000x Paired 7-Day Block Bootstrap
    print("\n==========================================================================")
    print("STAGE 5: 1,000x PAIRED 7-DAY BLOCK BOOTSTRAP VS BASELINE (NBO 10 bps)")
    print("==========================================================================")
    for tname, uni in [("8-COIN (2025-2026)", uni_8c), ("3-COIN 6Y (2021-2026)", uni_3c)]:
        print(f"\n--- {tname} ---")
        rb = simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=True)["r"]
        for cname, kw in candidates[1:]:
            rc = simulate_ananke_stress(uni, cost_bps=10.0, next_bar_open=True, **kw)["r"]
            bs = block_bootstrap(rb, rc, block=42, n_boot=1000, seed=42)
            print(
                f"  {cname:<24s}: P(DD<Base)={bs['p_dd_better']:5.1f}% (med {bs['med_d_dd']:+5.2f}%) | "
                f"P(Cal>Base)={bs['p_cal_better']:5.1f}% (med {bs['med_d_cal']:+.3f}) | "
                f"P(Sh>Base)={bs['p_sh_better']:5.1f}% (med {bs['med_d_sh']:+.3f})"
            )


if __name__ == "__main__":
    main()
