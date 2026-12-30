# elegos-runner v1.0.0 — 3-Pillar Orchestrator (`Lathesis` + `Althea` + `Ananke`)

Production paper-trading and replay orchestrator wiring all three canonical `elegos` pillars exclusively through their immutable Event Contracts:

1. **Ananke v1.0.0 (`AnankeAllocator`)** — 24h slow-clock directed contagion graph $B(t)$ & R1 Systemic Phase Brake ($q > 0.50$, $r_{\min} = 0.50$).
2. **Lathesis v1.0.0 (`LathesisModel`)** — 4h Asymmetric Macro-Wave Structural Escape (`EntrySignal` with rolling `sigma_macro`).
3. **Althea v1.0.1 (`AltheaModel`)** — Entry-locked `trade_sigma`, Entry-Time Volatility Targeting, Hamilton/PageCUSUM + Directional CUSUM gate, Calm Close-Trail, and Intrabar Emergency Breaker (`TradeReceipt`).

## Operational Guarantees
- **Closed-Candle Invariant**: Automatically drops any in-progress 4h Binance bar (`close_time >= now_ms`).
- **Idempotent Stepping**: Re-running `step` on an already-processed 4h timestamp is a safe no-op.
- **Atomic JSON Checkpointing**: Writes to `.tmp` then atomically swaps `state.json` via `os.replace`, guaranteeing bit-for-bit restart parity across all 3 engines.
- **Structured Audit Ledger**: Appends every closed trade to `trades.csv` and every 4h mark-to-market snapshot to `equity.csv`.

## Quick Start (Live 4h Paper-Trading)
```bash
# Install all 3 pillars + runner
pip install -e ./lathesis -e ./althea -e ./ananke -e ./elegos_runner

# 1. Cold-start warmup from Binance Vision 4h closed candles (260 bars ~ 43 days)
elegos-runner init --state-dir ./elegos_state --symbols BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT AVAXUSDT DOGEUSDT LINKUSDT

# 2. Periodic cron / GitHub Actions step (run every 4h at :01 UTC: 00:01, 04:01, 08:01, ...)
elegos-runner step --state-dir ./elegos_state

# 3. Inspect live portfolio state, open positions, and R1 regime
elegos-runner status --state-dir ./elegos_state

# 4. Continuous daemon mode (sleeps until next 4h candle close + buffer)
elegos-runner daemon --state-dir ./elegos_state --poll-buffer-sec 15
```
