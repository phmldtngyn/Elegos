# ELEGOS — Modular Multi-Asset Crypto Systematic Trading Architecture

**ELEGOS** is a zero-lookahead, 3-pillar quantitative trading engine for crypto spot and perpetual futures operating on `4h` macro bars. Every component communicates strictly through immutable Event Contracts, supports mid-stream atomic JSON checkpointing (`0.000e+00` state parity across restarts), and has been empirically stress-tested across 6 years of multi-regime market data (2021–2026) including **19,515 real historical 8h Binance Futures funding events**.

## System Architecture

```mermaid
flowchart LR
    Feed["Binance Vision 4h Closed-Candle Feed"] --> Lathesis["1. Lathesis v1.0.0
Macro-Wave Escape Entry"]
    Lathesis -->|"EntrySignal (entry_sigma_macro)"| Althea["2. Althea v1.0.2
Entry-Locked VT & Wick Circuit Breaker"]
    Althea -->|"PositionIntent"| Ananke["3. Ananke v1.0.0
24h EW + R1 Contagion Brake"]
    Ananke -->|"PortfolioTarget"| Runner["4. elegos-runner v1.0.1
Idempotent Orchestrator & Atomic JSON State"]
```

| Package | Version | Role | Unit Tests |
| :--- | :---: | :--- | :---: |
| [`packages/lathesis`](packages/lathesis) | `1.0.0` | Asymmetric Macro-Wave Structural Escape Entry (`4h` bars) | 6 / 6 |
| [`packages/althea`](packages/althea) | `1.0.2` | Per-trade entry-locked volatility (`entry_sigma_macro`), entry-time VT (`tv=0.55, w_min=0.35, w_max=1.00`), calm close-trail & intrabar wick circuit breaker | 17 / 17 |
| [`packages/ananke`](packages/ananke) | `1.0.0` | 24h slow-clock Equal-Weight allocator + R1 systemic contagion phase brake (`q_thresh=0.50, q_ceil=0.65, r_min=0.50`) | 8 / 8 |
| [`packages/elegos_runner`](packages/elegos_runner) | `1.0.1` | Production 4h paper/live orchestrator, Binance Vision feed, idempotency, atomic JSON checkpoints & CSV ledgers | 5 / 5 |

## Verified Performance Highlights

![ELEGOS Overview & Half-Kelly Leverage Sweep](results/figures/elegos_overview.png)

![ELEGOS 6-Year Annual Returns & 2022 Crash Protection](results/figures/elegos_annual_returns.png)

- **6-Year Multi-Regime (2021–2026, BTC/ETH/SOL, 1x Unlevered, 10 bps RT):** `+174.2%` net (`+18.7%` CAGR, `0.81` Sharpe, `21.7%` MaxDD, `0.86` Calmar, **6/6 calendar years positive**) vs. equal-weight Buy & Hold (`87.1%` MaxDD, `0.22` Calmar).
- **8-Coin Bear/Chop Stress Test (2025–2026, 1x Unlevered, 10 bps RT):** `+50.5%` net (`+24.2%` CAGR, `1.11` Sharpe, `16.9%` MaxDD, `1.43` Calmar) vs. equal-weight Buy & Hold `-70.1%` (`75.5%` MaxDD, `-1.03` Sharpe).
- **Real 8h Funding Audit (19,515 Binance Futures Events, 2021–2026):** Net carry impact `-15.49%` (`-3.1%/yr`, predominantly from Long funding), reducing 100%-Perp 1x CAGR to `+15.6%` (`0.68` Sharpe, `22.7%` MaxDD) and motivating Spot-Long + Perp-Short execution at `1x`.
- **Contagion Brake Stress Test (`Ananke R1`):** Cut 2022 Terra/3AC/FTX crash MaxDD by **36% relative** (`21.4% → 13.7%`) and beat Equal-Weight baseline MaxDD in `100.0%` (8-coin) and `98.7%` (6Y) of 1,000× 7-day paired block-bootstrap trials.
- **Half-Kelly Leverage Calibration:** Full Kelly on 6Y real-funding Perps is `3.74x` (Half-Kelly `1.87x`). Recommended personal-capital operating band is **`1.5x–2.0x`** (`+22.2%` to `+27.7%` 6Y CAGR; `+31.5%` to `+41.3%` 2Y 8-coin CAGR). Beyond `3x`, volatility drag dominates (`5.0x` underperforms `2.5x` over 6 years while suffering `80.3%` MaxDD).

Full tables and machine-readable artifacts are available in [`results/BENCHMARKS.md`](results/BENCHMARKS.md) and [`results/summary_metrics.json`](results/summary_metrics.json).

## Quick Start

### 1. Install All Packages Locally (Editable Mode)

```bash
pip install -r requirements.txt
pip install -e packages/lathesis -e packages/althea -e packages/ananke -e packages/elegos_runner
```

### 2. Run Full Test Suite (36 Unit Tests)

```bash
pytest packages/lathesis/tests packages/althea/tests packages/ananke/tests packages/elegos_runner/tests
```

### 3. Run One Live 4h Paper-Trading Cycle (Binance Vision)

```bash
python -m elegos_runner run-once --state-dir ./paper_state
```

## Repository Layout

```text
elegos/
├── packages/
│   ├── lathesis/           # Entry engine (v1.0.0)
│   ├── althea/             # Trade-risk & exit engine (v1.0.2)
│   ├── ananke/             # Portfolio allocator & R1 contagion brake (v1.0.0)
│   └── elegos_runner/      # 4h paper/live orchestrator (v1.0.1)
├── research/               # E2E streaming replay, 8h funding audit, ablation & stress tests
├── results/
│   ├── BENCHMARKS.md       # Complete empirical benchmark tables
│   ├── summary_metrics.json
│   ├── leverage_sweep_3coin_6y.csv
│   ├── leverage_sweep_8coin_2y.csv
│   └── figures/            # Publication-grade performance & Kelly sweep charts
├── requirements.txt
├── LICENSE
└── README.md
```

## Disclaimer

This repository is provided for quantitative research, educational, and software engineering demonstration purposes only and does not constitute financial or investment advice.
