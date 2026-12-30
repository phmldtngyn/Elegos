# Ananke v1.0.0 — Portfolio Risk-Budget Allocator (`elegos`)

**Ananke** is Pillar 3 of the `elegos` three-pillar quantitative trading architecture, sitting above **Lathesis** (Asymmetric Macro-Wave Entry) and **Althea** (Directional CUSUM Exit & Entry-Time Volatility Targeting).

## Core Philosophy & Empirical Design
Every component in Ananke v1.0 survived strict multi-cycle (`2021–2026`, 3-coin) and cross-asset (`2025–2026`, 8-coin) ablation, Next-Bar Open latency stress, 10–30 bps RT fee stress, 2D parameter plateau verification, and 1,000x paired 7-day block bootstrap:

1. **Equal-Weight Base Allocation ($1/n$)**: Because Althea already performs entry-time Volatility Targeting per asset, extra static risk-parity weighting (`Inverse-Vol`, `HRP`) double-penalizes high-trend assets over 6-year cycles.
2. **Directed Contagion Graph $B(t)$ & R1 Phase Brake ($q > 0.50$)**: Updated strictly causally on a **24h slow clock** (every 6 macro 4h bars, 30-day rolling window $W=180$). When effective directed coverage $q(t)$ crosses the theoretical non-self-averaging phase boundary $q_{\text{thresh}} = 0.50$, global risk budget $R_{\text{tot}}(t)$ compresses smoothly down to $r_{\min} = 0.50$ at $q_{\text{ceil}} = 0.65$.
3. **Entry-Locked Sizing Invariant**: Ananke budgets apply **only at trade entry** (`Size_i = (R_tot / n) * AltheaVT_i`). Open positions are never rebalanced intrabar, eliminating period-2 flapping and fee bleed.
4. **Optional EJP Eq. (1) Cluster Heat Gate (`heat_cap: float | None = None`)**: Disabled by default for maximum Next-Bar Open robustness; optionally enabled (e.g. `heat_cap=4.0`) for stricter tail-risk capping on larger ($n \ge 8$) universes.

## Verified Next-Bar Open Benchmarks (10 bps RT, paired with Lathesis v1.0 `macro_wave` + Althea 4h)
- **8-Coin Universe (`2025–2026`)**: Net `+32.6%`, Sharpe `+1.10` (vs Baseline `+1.03`), MaxDD `11.8%` (vs `15.8%`), Calmar `1.34` (vs `1.21`); 30/30 plateau cells beat baseline; `P(DD < Base) = 100.0%`.
- **3-Coin 6-Year Universe (`2021–2026`)**: Net `+132.1%`, Sharpe `+0.94`, MaxDD `16.5%` (vs `23.2%`, cutting 2022 Terra/FTX DD from `21.4%` to `13.7%`), Calmar `0.93` (vs `0.87`); `P(DD < Base) = 98.7%`.

## Quick Start
```bash
pip install -e .
ananke budget btc_2y_1h.csv eth_2y_1h.csv sol_2y_1h.csv --preset canonical_r1
ananke backtest btc_2y_1h.csv eth_2y_1h.csv sol_2y_1h.csv --preset canonical_r1 --next-bar-open
```
