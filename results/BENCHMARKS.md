# ELEGOS — Verified Empirical Benchmarks

All live-replay tests use **strict zero-lookahead 4h closed-bar streaming**, **10 bps round-trip transaction fees**, and the canonical production configuration (`k=6.0`, `target_vol=0.55`, `w_min=0.35`, `w_max=1.00`, `use_cusum_veto=False`, `Ananke R1: q_thresh=0.50, q_ceil=0.65, r_min=0.50`).

## 1. Core 1x Unlevered Benchmarks

| Testbed | Net Return | CAGR | Ann. Vol | Sharpe | MaxDD | Calmar | Trades |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3-Coin 6Y (2021–2026, Pre-Funding)** | **+174.17%** | **+18.69%** | 21.22% | **0.81** | **21.67%** | **0.86** | 256 |
| 3-Coin 6Y (2021–2026, Real 8h Perp Funding) | +134.80% | +15.60% | 21.20% | 0.68 | 22.70% | 0.69 | 256 |
| *3-Coin 6Y Buy & Hold EW (Benchmark)* | *+182.0%* | *+19.2%* | *71.6%* | *0.27* | *87.1%* | *0.22* | *—* |
| **8-Coin 2Y (2025–2026 Bear/Chop, Pre-Funding)** | **+50.48%** | **+24.22%** | 19.47% | **1.11** | **16.89%** | **1.43** | 211 |
| *8-Coin 2Y Buy & Hold EW (Benchmark)* | *-70.1%* | *—* | *—* | *-1.03* | *75.5%* | *—* | *—* |

**6-Year Calendar Breakdown (3-Coin 1x Pre-Funding — 6/6 Years Positive):**
- `2021: +13.1%` | `2022: +15.6%` | `2023: +30.2%` | `2024: +2.8%` | `2025: +13.4%` | `2026: +38.2%`

## 2. Real Binance Futures 8h Funding Rate Audit (2021–2026)

Audited across **19,515 historical 8h funding events** pulled from official Binance Vision Futures archives (`BTCUSDT`, `ETHUSDT`, `SOLUSDT`):
- Mean annualized funding: `BTCUSDT +10.62%/yr` (86.1% positive), `ETHUSDT +11.24%/yr` (84.1% positive), `SOLUSDT +0.94%/yr` (71.3% positive; 2022: `-35.6%`).
- Strategy impact (100% Perps): Long funding `-15.33%` (4,977 events), Short funding `-0.16%` (2,514 events), Net `-15.49%` (`-3.1%/yr` CAGR drag).
- **Execution Insight:** At `1x`, executing **Spot-Long + Perp-Short** eliminates nearly the entire `-3.1%/yr` Long carry drag.

## 3. Ananke R1 Contagion Brake Ablation & Stress Tests

- **2022 Terra/3AC/FTX Crash (`mean q = 0.608`):** Slashed MaxDD from `21.4%` → `13.7%` (**-36% relative drawdown reduction**).
- **1,000× 7-Day Paired Block Bootstrap:** `P(DD < Base) = 100.0%` (8-coin) and `98.7%` (3-coin 6Y).
- **2D Parameter Plateau (`q_thresh × r_min`):** Beat baseline in `30/30` cells (8-coin) and `25/30` cells (3-coin 6Y).
- **Pruned Mechanisms (Ablation-Driven Simplification):** Removed lagging `Realized-DD Brake`, `HRP`, `Inverse-Vol` (double-penalized volatility alongside `Althea VT`), standalone static `L_in` weighting, and 1h-era `PageCUSUM` veto in `macro_wave()` (which suppressed 25 valid 4h breakouts).

## 4. Half-Kelly Leverage Sweep ($1,000 Initial Capital, 100% Perps)

### 3-Coin 6Y (2021–2026, Real 8h Funding — Full Kelly $L^* = 3.74\text{x}$, Half-Kelly $= 1.87\text{x}$)

| Leverage | Ending Equity | CAGR | Ann. Vol | MaxDD | Calmar | Worst 4h Bar | Max Notional |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.0x | $2,348 | +15.6% | 21.2% | 22.7% | 0.69 | -9.4% | 100% |
| **1.5x** | **$3,256** | **+22.2%** | 31.8% | **32.4%** | **0.69** | -14.1% | 150% |
| **2.0x** | **$4,221** | **+27.7%** | 42.3% | **41.7%** | **0.67** | -18.8% | 200% |
| 2.5x | $5,111 | +31.9% | 52.9% | 50.2% | 0.64 | -23.5% | 250% |
| 3.0x | $5,777 | +34.7% | 63.5% | 57.8% | 0.60 | -28.1% | 300% |
| 4.0x | $5,976 | +35.5% | 84.7% | 70.6% | 0.50 | -37.5% | 400% |
| 5.0x | $4,616 | +29.7% | 105.8% | 80.3% | 0.37 | -46.9% | 500% |

### 8-Coin 2Y (2025–2026, Est. -2.5%/yr Funding — Full Kelly $L^* = 5.55\text{x}$, Half-Kelly $= 2.78\text{x}$)

| Leverage | Ending Equity | CAGR | Ann. Vol | MaxDD | Calmar | Worst 4h Bar | Max Notional |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1.0x | $1,436 | +21.2% | 19.5% | 17.5% | 1.21 | -5.4% | 93% |
| **1.5x** | **$1,675** | **+31.5%** | 29.2% | **25.2%** | **1.25** | -8.2% | 140% |
| **2.0x** | **$1,919** | **+41.3%** | 39.0% | **32.2%** | **1.28** | -10.9% | 186% |
| 2.5x | $2,160 | +50.5% | 48.7% | 38.6% | 1.31 | -13.6% | 233% |
| 3.0x | $2,388 | +58.7% | 58.5% | 44.5% | 1.32 | -16.3% | 279% |
| 4.0x | $2,768 | +71.6% | 78.0% | 54.7% | 1.31 | -21.8% | 372% |
| 5.0x | $2,984 | +78.6% | 97.4% | 63.2% | 1.24 | -27.2% | 465% |
