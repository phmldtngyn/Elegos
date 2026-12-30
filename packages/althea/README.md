# Althea

**Althea** is a strictly causal, pure NumPy/Pandas production exit, regime-monitoring, and volatility-targeting model designed for 24/7 crypto markets.

## Quick Start

```python
from althea import AltheaModel, AltheaConfig, load_ohlcv_csv

df_5m = load_ohlcv_csv("BTC_5m.csv")
model = AltheaModel(AltheaConfig.late_entry(target_vol=0.35, cost_bps=10.0))
result = model.backtest(df_5m, train_macro_bars=350)
print(result.metrics)
```

### Live / Paper-Trading Streaming API

```python
model = AltheaModel(AltheaConfig.early_entry(target_vol=0.35))
model.fit(df_1h_train)

# Every 5 minutes (Black-Swan Emergency Guard at 5.0 sigma):
dec_5m = model.on_micro_bar(close_5m)

# Every 1 hour close (Calm Macro Trail + ClimaxW2 + Directional CUSUM + Stretch Veto + VT):
dec_1h = model.on_macro_bar(open_px, high_px, low_px, close_px, volume=vol, entry_signal=sig)

# Crash-safe persistence:
snap = model.checkpoint()
model.restore(snap)
```

### CLI

```bash
pip install -e .
python3 -m althea --csv path/to/BTC_5m.csv --preset late_entry
```

## Built-In Presets

| Preset | Best For | Exit & Risk Rules |
| :--- | :--- | :--- |
| `AltheaConfig.early_entry()` | Early-trend / high-quality alpha signals | Calm Static `3.0σ` Close-Trail (`1h`), `5.0σ` `5m` Emergency Guard, Entry-Time Volatility Targeting (`35%`, `72h EWMA`) |
| `AltheaConfig.late_entry()` | Lagging crossover signals on `BTC`/`ETH` | `3.0σ` Trail + Profit-Ratchet (`k_min=1.2σ`) + Directional CUSUM (`ER>=0.35`) + Non-Sticky `ClimaxW2` (`M>=3.5σ, R>=1.7σ, V>=3x`) + Anti-Chase Stretch Veto (`<=2.0σ`) + Volatility Targeting |
| `AltheaConfig.altcoin_momentum()` | High-beta parabolic alts (`SOL`, AnnVol > 58%) | Same as `late_entry` with `max_entry_stretch=None` |

## Verified Empirical Benchmarks (Real Binance 1h Data, 10 bps Fee)

- **500-Trade Isolated Multi-Regime & Black-Swan Audit** *(2021 China Crash, 2022 FTX Collapse, 2025-2026 BTC/ETH/SOL)*:
  - **Good Trends**: `55.8%` Miracle MFE capture (`early_entry`).
  - **Bad / Wrong-Way Entries**: avoids `74.1%–78.2%` of peak MAE loss.
  - **Adverse Black Swans (`MAE -15.4%`)**: avoids `80.9%–84.4%` of peak loss; worst trade `-31.9% -> -7.1%`; avg exit `5.8h`.
- **Multi-Asset Rolling Walk-Forward (`k=3.0`, 10 bps)**:
  - **BTC 2Y (`2025–2026`, `late_entry`)**: `+41.09%`, Sharpe `+1.06`, Max DD `23.8%` (vs MA raw `-12.04%`, DD `51.9%`).
  - **ETH 1Y (`2026`, `late_entry`)**: `+9.57%`, Sharpe `+0.56`, Max DD `12.8%`, Underwater `91.2d`.
  - **SOL 1Y (`2026`, `altcoin_momentum`)**: `+33.77%`, Sharpe `+1.45`, Max DD `10.4%`.
  - **3-Asset Vol-Targeted Portfolio (`BTC+ETH+SOL`, 2026, `tgt=45%`)**: **`+45.57%`, Sharpe `+2.19`, Max DD `11.39%`, Calmar `4.40`, Underwater `80.8d`**.
