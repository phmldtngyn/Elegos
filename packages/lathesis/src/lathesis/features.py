"""Strictly causal resampling and feature extraction for Lathesis."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd

from lathesis.config import LathesisConfig


def resample_ohlcv(df: pd.DataFrame, rule: str = "4h") -> pd.DataFrame:
    """Resample OHLC(V) DataFrame with DatetimeIndex to target macro rule."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("df must have a DatetimeIndex")
    agg_map: dict[str, str] = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg_map["volume"] = "sum"
    return df.sort_index().resample(rule).agg(agg_map).dropna()


def compute_causal_features(df_macro: pd.DataFrame, cfg: LathesisConfig) -> dict[str, np.ndarray]:
    """Compute strictly causal feature arrays at bar t using ONLY information <= t.

    Channel highs/lows are strictly shifted by 1 bar (`shift(1)`) so breakout comparison
    `close[t] > hi_prior[t]` never peeks at bar t's own high/low or any future bar.
    """
    o = df_macro["open"].to_numpy(dtype=float)
    h = df_macro["high"].to_numpy(dtype=float)
    l = df_macro["low"].to_numpy(dtype=float)
    c = df_macro["close"].to_numpy(dtype=float)
    v = df_macro["volume"].to_numpy(dtype=float) if "volume" in df_macro.columns else np.ones(len(c), dtype=float)
    n = len(c)

    logc = np.log(np.maximum(c, 1e-12))
    lr = np.zeros(n, dtype=float)
    if n > 1:
        lr[1:] = np.diff(logc)

    # Strictly causal rolling baseline sigma_macro (no bfill lookahead; NaN until min_periods)
    r_s = pd.Series(lr)
    min_sig = max(10, cfg.sigma_bars // 4)
    sigma_macro = np.sqrt(r_s.pow(2).rolling(cfg.sigma_bars, min_periods=min_sig).mean().to_numpy())
    sigma_macro = np.where(np.isnan(sigma_macro), np.nan, np.maximum(sigma_macro, 1e-4))

    # Strictly causal EWMA fast volatility (recursive, matches streaming 1-to-1)
    ewma_var = r_s.pow(2).ewm(span=cfg.vol_span_bars, adjust=False).mean().to_numpy()
    sigma_fast = np.sqrt(np.maximum(ewma_var, 1e-12))
    ann_vol = np.sqrt(np.maximum(ewma_var, 1e-12) * float(cfg.macro_bars_per_year))

    # Strictly causal macro EMA (recursive, matches streaming 1-to-1)
    ema_macro = pd.Series(c).ewm(span=cfg.macro_ema_bars, adjust=False).mean().to_numpy()

    # Prior Donchian channel (shifted by 1 bar for strict causality)
    hi_prior = pd.Series(h).rolling(cfg.donchian_bars, min_periods=cfg.donchian_bars).max().shift(1).to_numpy()
    lo_prior = pd.Series(l).rolling(cfg.donchian_bars, min_periods=cfg.donchian_bars).min().shift(1).to_numpy()

    # Volatility-normalized macro drift (z_drift_30d)
    d_bars = cfg.drift_bars
    z_drift = np.full(n, np.nan, dtype=float)
    if n > d_bars:
        ret_d = logc[d_bars:] - logc[:-d_bars]
        z_drift[d_bars:] = ret_d / np.maximum(sigma_fast[d_bars:] * math.sqrt(float(d_bars)), 1e-6)

    return {
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "lr": lr,
        "sigma_macro": sigma_macro,
        "sigma_fast": sigma_fast,
        "ann_vol": ann_vol,
        "ema_macro": ema_macro,
        "hi_prior": hi_prior,
        "lo_prior": lo_prior,
        "z_drift": z_drift,
    }
