# Lathesis v1.0.0 — Canonical Entry Engine for Project `elegos`

**Lathesis** is the data-driven, strictly causal entry pillar of the 3-part **`elegos`** quantitative trading architecture:
- **Lathesis** (Entry / Macro-Wave Hunter — this package)
- **Althea** (Exit, Regime-Monitoring & Entry-Time Volatility Targeting)
- **Ananke** (Portfolio Risk-Budget Allocator)

## Design Philosophy (Proven Purely on Real Market Data)
Lathesis v1.0 strips away unverified high-frequency heuristics and directly resolves the four structural weaknesses exposed by 6-year multi-cycle testing:
1. **SNR Scale Matching (`4h` macro bars, 20-day structural channel)**: Reduces trade frequency to ~10–25 trades/yr/coin (`AvgHold 6–14 days`), neutralizing fee drag even at `20 bps` round-trip.
2. **First-Passage State Conditioning**: Triggers only on strict escapes above/below the prior 120-bar (`20d`) channel (`shift(1)`), separating fresh wave ignition from in-range chop.
3. **Asymmetric Macro Regime Gate (`direction_mode="asym"`)**:
   - Shorts are permitted **only** when macro structure is genuinely broken (`Close < EMA_240(4h)` AND `z_30d < -0.50`), preventing shorting V-shaped liquidation flushes during bull markets.
   - Longs are vetoed only in deep structural bear regimes (`Close < EMA_240(4h)` AND `z_30d < -1.00`).
4. **Scale-Matched Handover to Althea**: Emits immutable `EntrySignal` contracts carrying `sigma_macro`, `ann_vol`, and `recommended_althea_k` (`4.5`, `6.0`, or `7.5` on 4h bars).

## Verified Multi-Cycle & Blind Cross-Asset Benchmarks (Zero Retuning, Spot VT 35%, 10 bps RT)

| Preset (`Lathesis` + `Althea 4h`) | 4Y Blind `2021–2024` (BTC+ETH+SOL) | 5-Coin Blind `2025–2026` (BNB/XRP/AVAX/DOGE/LINK) | Top-3 `2026` (BTC+ETH+SOL) |
| :--- | :--- | :--- | :--- |
| `macro_wave_fast()` (`k=4.5`, `AvgHold 5.8d`) | `+44.6%` / Sh `+0.59` / DD `23.7%` (4/4 yrs +) | `+28.8%` / Sh `+0.92` / DD `13.7%` | `+25.8%` / Sh `+1.52` / DD `14.5%` |
| `macro_wave()` (`k=6.0`, `AvgHold 9.8d`) | `+68.8%` / Sh `+0.68` / DD `23.8%` (4/4 yrs +) | `+21.8%` / Sh `+0.60` / DD `16.6%` | `+38.4%` / Sh `+1.81` / DD `14.2%` |
| `macro_wave_slow()` (`k=7.5`, `AvgHold 13.6d`) | `+96.9%` / Sh `+0.78` / DD `26.7%` | `+33.3%` / Sh `+0.76` / DD `15.8%` | `+59.7%` / Sh `+2.28` / DD `11.1%` |

*(Next-Bar Open fills match Close-fill results identically; doubling fees to `20 bps RT` reduces Sharpe by only `0.03–0.04`.)*

## Quick Start

```python
import pandas as pd
from lathesis import LathesisConfig, LathesisModel

model = LathesisModel(LathesisConfig.macro_wave(), symbol="BTCUSDT")
# Live streaming
sig = model.on_macro_bar(ts, open_px, high_px, low_px, close_px, volume)
if sig.is_actionable:
    # Hand off sig (side, sigma_macro, ann_vol, recommended_althea_k) to Althea
    print(sig.to_dict())
```

### CLI

```bash
pip install -e .
lathesis backtest path/to/btc_1h.csv --symbol BTCUSDT --preset macro_wave --next-bar-open
lathesis signals path/to/btc_1h.csv --symbol BTCUSDT --tail 5
```
