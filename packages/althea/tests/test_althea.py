"""Automated 16-test verification suite for Althea v1.0.0."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from althea import (
    AltheaConfig,
    AltheaModel,
    ERIConfig,
    ERIEngine,
    HamiltonFilter,
    PageCUSUMMonitor,
    RegimeUKF,
    TradeState,
    build_regime_params,
    calibrate_dynamics,
    ma_crossover_signals,
    resample_ohlcv,
    rogers_satchell,
    run_backtest,
    train_rbsde_coefficients,
)


def _synthetic_ohlcv(n_bars: int = 400, start_price: float = 50_000.0, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="5min", tz="UTC")
    rets = rng.normal(0.0, 0.0025, size=n_bars)
    closes = start_price * np.exp(np.cumsum(rets))
    opens = np.concatenate([[start_price], closes[:-1]])
    spread = np.abs(rng.normal(0.0, 0.001, size=n_bars))
    highs = np.maximum(opens, closes) * np.exp(spread)
    lows = np.minimum(opens, closes) * np.exp(-spread)
    vols = rng.lognormal(mean=5.0, sigma=0.7, size=n_bars)
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


def test_crypto_dt_and_cost_units() -> None:
    cfg = ERIConfig()
    assert math.isclose(cfg.dt, 1.0 / (365 * 288), rel_tol=1e-12)
    assert math.isclose(cfg.c0, 0.001, rel_tol=1e-12)


def test_rogers_satchell_non_negative() -> None:
    assert rogers_satchell(100.0, 102.0, 99.0, 101.0) >= 0.0
    assert rogers_satchell(100.0, 100.0, 100.0, 100.0) == 0.0


def test_ukf_log_variance_alignment() -> None:
    cfg = ERIConfig(sigma_obs=0.05)
    rp = build_regime_params(cfg)[1]
    ukf = RegimeUKF(cfg, rp)
    true_log_var = math.log(0.64)
    for _ in range(80):
        x, P, ll, _ = ukf.update(np.array([0.0, true_log_var]), q=0.0)
        assert np.all(np.isfinite(x)) and np.all(np.linalg.eigvalsh(P) > 0) and math.isfinite(ll)
    assert abs(ukf.x[1] - true_log_var) < 0.05


def test_hamilton_filter_probability_conservation() -> None:
    hf = HamiltonFilter(q01=500.0, q10=500.0, dt=1.0 / 105120)
    for ll in [(-10.0, -2.0), (-5000.0, -5000.0), (1.0, -1000.0)]:
        pi, comb = hf.update(np.array(ll))
        assert math.isclose(float(np.sum(pi)), 1.0, abs_tol=1e-9)
        assert np.all(pi > 0.0) and np.all(pi < 1.0) and math.isfinite(comb)


def test_rbsde_driver_sign_monotonicity() -> None:
    eng_low = ERIEngine(ERIConfig(Gamma=0.1))
    eng_high = ERIEngine(ERIConfig(Gamma=2.0))
    betas = np.zeros((10, 12), dtype=float)
    eng_low.load_betas(betas)
    eng_high.load_betas(betas)
    t_low, t_high = TradeState(), TradeState()
    t_low.open_trade(100.0, q=1)
    t_high.open_trade(100.0, q=1)
    assert eng_high.step(100.0, 102.0, 99.0, 100.5, 100.0, t_high).eri < eng_low.step(100.0, 102.0, 99.0, 100.5, 100.0, t_low).eri


def test_scale_invariance() -> None:
    cfg = ERIConfig()
    policy = train_rbsde_coefficients(cfg, n_paths=40, horizon_bars=15, seed=11)

    def run_scaled(mult: float) -> float:
        eng = ERIEngine(cfg)
        eng.load_betas(policy.betas)
        ts = TradeState()
        ts.open_trade(100.0 * mult, q=1)
        return eng.step(100.0 * mult, 101.5 * mult, 99.5 * mult, 101.0 * mult, 100.0 * mult, ts).eri

    assert math.isclose(run_scaled(1.0), run_scaled(1000.0), rel_tol=1e-9, abs_tol=1e-12)


def test_entry_signals_unit_magnitude() -> None:
    sig = ma_crossover_signals(_synthetic_ohlcv(250), fast=5, slow=20)
    assert set(sig.unique()).issubset({-1, 0, 1})


def test_page_cusum_degradation_and_recovery() -> None:
    mon = PageCUSUMMonitor(slack_k=0.5, warning_h=4.0, halt_h=8.0)
    mon.calibrate(np.random.default_rng(1).normal(0.0, 1.0, size=200))
    for _ in range(50):
        st = mon.update(-5.0)
    assert st.halt and st.statistic <= 16.0 + 1e-9
    for _ in range(40):
        st = mon.update(0.0)
    assert not st.halt


def test_cusum_position_invariance() -> None:
    cfg = ERIConfig()
    ef, eo = ERIEngine(cfg), ERIEngine(cfg)
    tf, to = TradeState(), TradeState()
    to.open_trade(100.0, q=1)
    assert math.isclose(ef.step(100.0, 101.0, 99.0, 100.2, 100.0, tf).log_lik, eo.step(100.0, 101.0, 99.0, 100.2, 100.0, to).log_lik, rel_tol=1e-6)


def test_calibrate_dynamics_consistency() -> None:
    cal_cfg, rep = calibrate_dynamics(_synthetic_ohlcv(500, seed=123), ERIConfig(Gamma=0.15, cost_bps=8.0))
    assert cal_cfg.Gamma == 0.15 and cal_cfg.cost_bps == 8.0
    assert math.isclose(cal_cfg.V_bar, math.exp(cal_cfg.b_bar), rel_tol=1e-12)
    assert rep.n_bars == 500


def test_rbsde_backtest_runs() -> None:
    res = run_backtest(_synthetic_ohlcv(260, start_price=65_000.0), train_bars=120, horizon_bars=20, n_paths=40, fast_ma=6, slow_ma=18, seed=3)
    assert not res.bars.empty and math.isfinite(res.metrics["annualized_sharpe"])


def test_althea_presets_backtest() -> None:
    df_5m = _synthetic_ohlcv(n_bars=12 * 180, start_price=65_000.0, seed=55)
    for preset_cfg in [
        AltheaConfig.early_entry(target_vol=0.35),
        AltheaConfig.late_entry(target_vol=0.35),
        AltheaConfig.altcoin_momentum(target_vol=0.35),
    ]:
        cfg = AltheaConfig(**{**preset_cfg.__dict__, "fast_ma": 6, "slow_ma": 18})
        res = AltheaModel(cfg).backtest(df_5m, train_macro_bars=60)
        assert math.isfinite(res.metrics["annualized_sharpe"])
        assert sum(res.exit_reasons.values()) == len(res.trades)


def test_althea_volatility_targeting_bounds() -> None:
    df_5m = _synthetic_ohlcv(n_bars=12 * 180, start_price=65_000.0, seed=99)
    cfg = AltheaConfig.late_entry(target_vol=0.35)
    cfg = AltheaConfig(**{**cfg.__dict__, "fast_ma": 6, "slow_ma": 18, "w_min": 0.20, "w_max": 1.0})
    res = AltheaModel(cfg).backtest(df_5m, train_macro_bars=60)
    if not res.trades.empty:
        assert (res.trades["weight"] >= 0.20 - 1e-12).all()
        assert (res.trades["weight"] <= 1.0 + 1e-12).all()


def test_althea_stretch_veto_reduces_or_matches_trades() -> None:
    df_5m = _synthetic_ohlcv(n_bars=12 * 200, start_price=65_000.0, seed=77)
    base = AltheaConfig(fast_ma=6, slow_ma=18, max_entry_stretch=None)
    strict = AltheaConfig(fast_ma=6, slow_ma=18, max_entry_stretch=0.05)
    r_base = AltheaModel(base).backtest(df_5m, train_macro_bars=60)
    r_strict = AltheaModel(strict).backtest(df_5m, train_macro_bars=60)
    assert len(r_strict.trades) <= len(r_base.trades)


def test_althea_live_streaming_and_emergency_circuit_breaker() -> None:
    df_5m = _synthetic_ohlcv(n_bars=12 * 80, start_price=50_000.0, seed=12)
    df_1h = resample_ohlcv(df_5m, "1h")
    m = AltheaModel(AltheaConfig.early_entry(target_vol=0.35))
    m.fit(df_1h.iloc[:60])
    bar = df_1h.iloc[60]
    dec = m.on_macro_bar(float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"]), volume=float(bar["volume"]), entry_signal=1)
    assert dec.action == "ENTER_LONG" and m.q == 1
    # Simulate a sudden -15% flash crash on 5m bar -> must fire micro_emergency
    crash_dec = m.on_micro_bar(float(bar["close"]) * 0.85)
    assert crash_dec.action == "EXIT" and crash_dec.reason == "micro_emergency" and m.q == 0


def test_althea_checkpoint_restore_exact_equivalence() -> None:
    df_1h = resample_ohlcv(_synthetic_ohlcv(n_bars=12 * 80, seed=21), "1h")
    m1 = AltheaModel(AltheaConfig.late_entry(target_vol=0.35))
    m1.fit(df_1h.iloc[:60])
    r = df_1h.iloc[60]
    m1.on_macro_bar(r["open"], r["high"], r["low"], r["close"], volume=r["volume"], entry_signal=1)
    snap = m1.checkpoint()

    m2 = AltheaModel(AltheaConfig.late_entry(target_vol=0.35))
    m2.restore(snap)
    r2 = df_1h.iloc[61]
    d1 = m1.on_macro_bar(r2["open"], r2["high"], r2["low"], r2["close"], volume=r2["volume"], entry_signal=0)
    d2 = m2.on_macro_bar(r2["open"], r2["high"], r2["low"], r2["close"], volume=r2["volume"], entry_signal=0)
    assert d1.action == d2.action
    assert math.isclose(d1.unrealized_log_ret, d2.unrealized_log_ret, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(d1.weight, d2.weight, rel_tol=1e-12)
