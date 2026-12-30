"""Unit and invariant test suite for Lathesis v1.0."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
import pytest

from lathesis import EntrySignal, LathesisConfig, LathesisModel, resample_ohlcv


def _make_synthetic_4h(n: int = 500, seed: int = 7, drift: float = 0.0005) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="4h", tz="UTC")
    rets = drift + rng.normal(0.0, 0.012, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.r_[100.0, close[:-1]]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=n))
    vol = rng.lognormal(mean=5.0, sigma=0.4, size=n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_config_validation_and_presets() -> None:
    cfg = LathesisConfig.macro_wave()
    assert cfg.donchian_bars == 120
    assert cfg.direction_mode == "asym"
    assert cfg.recommended_althea_k == 6.0
    assert LathesisConfig.macro_wave_slow().recommended_althea_k == 7.5
    assert LathesisConfig.macro_wave_fast().recommended_althea_k == 4.5
    assert LathesisConfig.long_only().direction_mode == "long_only"
    assert LathesisConfig.symmetric().direction_mode == "sym"

    with pytest.raises(ValueError):
        LathesisConfig(direction_mode="invalid")
    with pytest.raises(ValueError):
        LathesisConfig(donchian_bars=2)
    with pytest.raises(ValueError):
        LathesisConfig(recommended_althea_k=0.0)


def test_strict_causality_zero_lookahead() -> None:
    """Mutating future bars t > T must produce bit-for-bit identical signals for all t <= T."""
    df1 = _make_synthetic_4h(n=450, seed=11)
    df2 = df1.copy()
    cut = 320
    df2.iloc[cut:, df2.columns.get_loc("close")] *= 3.5
    df2.iloc[cut:, df2.columns.get_loc("high")] *= 4.0
    df2.iloc[cut:, df2.columns.get_loc("low")] *= 0.3

    model = LathesisModel(LathesisConfig.macro_wave())
    s1 = model.signal_series(df1, already_macro=True).iloc[:cut]
    s2 = model.signal_series(df2, already_macro=True).iloc[:cut]
    assert (s1 == s2).all()


def test_streaming_matches_batch_exactly() -> None:
    """Bar-by-bar .on_macro_bar() must match vectorized .signal_series() 100% identically."""
    df = _make_synthetic_4h(n=420, seed=23, drift=0.0004)
    cfg = LathesisConfig.macro_wave()
    batch_model = LathesisModel(cfg, symbol="ETHUSDT")
    batch_sigs = batch_model.generate_signals(df, symbol="ETHUSDT", already_macro=True)

    stream_model = LathesisModel(cfg, symbol="ETHUSDT")
    stream_sigs = [
        stream_model.on_macro_bar(ts, r["open"], r["high"], r["low"], r["close"], r["volume"])
        for ts, r in df.iterrows()
    ]

    assert len(batch_sigs) == len(stream_sigs)
    for b, s in zip(batch_sigs, stream_sigs):
        assert b.side == s.side
        assert b.reason == s.reason
        if not math.isnan(b.sigma_macro):
            assert math.isclose(b.sigma_macro, s.sigma_macro, rel_tol=1e-9, abs_tol=1e-12)
        if not math.isnan(b.z_drift_30d):
            assert math.isclose(b.z_drift_30d, s.z_drift_30d, rel_tol=1e-9, abs_tol=1e-12)


def test_checkpoint_restore_bit_for_bit() -> None:
    """Mid-stream checkpoint + restore must match an uninterrupted run identically."""
    df = _make_synthetic_4h(n=380, seed=31, drift=-0.0006)
    cfg = LathesisConfig.macro_wave()

    m_full = LathesisModel(cfg, symbol="SOLUSDT")
    full_out = [
        m_full.on_macro_bar(ts, r["open"], r["high"], r["low"], r["close"], r["volume"])
        for ts, r in df.iterrows()
    ]

    m_split = LathesisModel(cfg, symbol="SOLUSDT")
    split_point = 240
    m_split.warmup(df.iloc[:split_point])
    ckpt = m_split.checkpoint()

    m_resumed = LathesisModel(cfg, symbol="SOLUSDT")
    m_resumed.restore(ckpt)
    resumed_out = [
        m_resumed.on_macro_bar(ts, r["open"], r["high"], r["low"], r["close"], r["volume"])
        for ts, r in df.iloc[split_point:].iterrows()
    ]

    for a, b in zip(full_out[split_point:], resumed_out):
        assert a.side == b.side
        assert a.reason == b.reason
        assert math.isclose(a.ann_vol, b.ann_vol, rel_tol=1e-12)


def test_asymmetric_gate_and_long_only_invariants() -> None:
    """long_only must never emit -1; asym must block shorts in strong bull and allow in deep bear."""
    df_bull = _make_synthetic_4h(n=450, seed=5, drift=+0.003)
    df_bear = _make_synthetic_4h(n=450, seed=5, drift=-0.003)

    m_lo = LathesisModel(LathesisConfig.long_only())
    assert (m_lo.signal_series(df_bear, already_macro=True) >= 0).all()

    m_asym = LathesisModel(LathesisConfig.macro_wave())
    s_bull = m_asym.signal_series(df_bull, already_macro=True)
    s_bear = m_asym.signal_series(df_bear, already_macro=True)
    assert (s_bull >= 0).all()       # No shorts during strong bull trend
    assert (s_bear == -1).any()      # Shorts fire during structural bear breakdown


def test_event_contract_and_backtest_smoke() -> None:
    df_1h = _make_synthetic_4h(n=480, seed=42, drift=0.0008)
    # Test resampling + coupled backtest execution
    model = LathesisModel(LathesisConfig.macro_wave(), symbol="BTCUSDT")
    res_close = model.backtest_with_althea(df_1h, already_macro=True, cost_bps=10.0, next_bar_open=False)
    res_open = model.backtest_with_althea(df_1h, already_macro=True, cost_bps=10.0, next_bar_open=True)
    assert res_close.metrics["num_trades"] >= 1
    assert res_open.metrics["num_trades"] >= 1
    assert res_close.metrics["max_drawdown_pct"] >= 0.0

    sig = model.generate_signals(df_1h, already_macro=True)[-1]
    assert isinstance(sig, EntrySignal)
    d = sig.to_dict()
    assert d["symbol"] == "BTCUSDT"
    assert d["recommended_althea_k"] == 6.0
