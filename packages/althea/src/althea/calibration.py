"""Data-driven econometric calibration of market dynamics strictly on training data."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import numpy as np
import pandas as pd

from althea.config import ERIConfig
from althea.estimators import RSEWMAEstimator, rogers_satchell


@dataclass(frozen=True)
class CalibrationReport:
    """Summary of parameters estimated from df_train."""

    n_bars: int
    V_bar: float
    b_bar: float
    a_bar: float
    xi_bar: float
    sigma_obs: float
    Theta_Z: float
    q01: float
    q10: float
    rho_0: float
    rho_1: float


def calibrate_dynamics(
    df_train: pd.DataFrame,
    base_cfg: ERIConfig | None = None,
) -> tuple[ERIConfig, CalibrationReport]:
    """Estimate market dynamics (Group 3 parameters) strictly from df_train.

    Eliminates manual tuning of V_bar, b_bar, a_bar, xi_bar, sigma_obs, Theta_Z,
    q01, q10, rho_0, and rho_1 using robust AR(1)/OU and Markov-transition estimators,
    while preserving market-fixed constants (Group 1), numerical guards (Group 2),
    and operator risk preferences (Group 4: Gamma, omega_*, CUSUM thresholds).
    """
    cfg = base_cfg or ERIConfig()
    if len(df_train) < max(60, cfg.rs_w * 3):
        raise ValueError(f"Need at least {max(60, cfg.rs_w * 3)} training bars to calibrate dynamics")

    dt = cfg.dt
    opens = df_train["open"].to_numpy(dtype=float)
    highs = df_train["high"].to_numpy(dtype=float)
    lows = df_train["low"].to_numpy(dtype=float)
    closes = df_train["close"].to_numpy(dtype=float)

    rs_est = RSEWMAEstimator(w=cfg.rs_w, dt=dt)
    log_var_ewma = np.empty(len(df_train), dtype=float)
    log_var_raw = np.empty(len(df_train), dtype=float)

    for i in range(len(df_train)):
        rs_i = rogers_satchell(float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i]))
        _, _, lv = rs_est.update(float(opens[i]), float(highs[i]), float(lows[i]), float(closes[i]))
        log_var_ewma[i] = lv
        log_var_raw[i] = math.log(max(rs_i / dt, 1e-12))

    # Drop initial EWMA warmup bars
    warmup = min(cfg.rs_w, len(df_train) // 5)
    y = log_var_ewma[warmup:]
    y_raw = log_var_raw[warmup:]
    rets = np.diff(np.log(closes))[warmup - 1 :] if warmup > 0 else np.diff(np.log(closes))
    # Align lengths (dy has len(y)-1)
    dy = np.diff(y)
    rets = rets[: len(dy)]

    # 1. Baseline log-variance b_bar and variance V_bar = exp(b_bar)
    b_bar = float(np.clip(np.median(y), -8.0, 2.0))
    V_bar = float(math.exp(b_bar))

    # 2. Exact discrete OU / AR(1) fit on y_t = c + phi * y_{t-1} + u_t
    y_prev = y[:-1]
    y_curr = y[1:]
    var_prev = float(np.var(y_prev))
    if var_prev > 1e-10:
        cov_lag1 = float(np.mean((y_prev - np.mean(y_prev)) * (y_curr - np.mean(y_curr))))
        phi = float(np.clip(cov_lag1 / var_prev, 0.05, 0.9995))
    else:
        phi = 0.99

    a_bar = float(np.clip(-math.log(phi) / dt, 1.0, 500.0))
    resid = y_curr - (float(np.mean(y_curr)) - phi * float(np.mean(y_prev)) + phi * y_prev)
    sigma_u2 = max(float(np.var(resid)), 1e-10)
    xi_bar = float(np.clip(math.sqrt((2.0 * a_bar * sigma_u2) / max(1.0 - phi * phi, 1e-6)), 0.1, 15.0))

    # 3. Robust observation noise std on raw log-variance
    obs_diff = y_raw - y
    # Filter out flat-bar floor artifacts where rs_i == 0
    valid_obs = obs_diff[y_raw > math.log(1e-10)]
    if valid_obs.size >= 20:
        med_d = float(np.median(valid_obs))
        mad_d = float(np.median(np.abs(valid_obs - med_d)))
        sigma_obs = float(np.clip(1.4826 * mad_d, 0.10, 1.50))
    else:
        sigma_obs = cfg.sigma_obs

    # 4. Regime spread Theta_Z and empirical 2-state Markov transition rates
    q25, q75 = np.percentile(y, [25.0, 75.0])
    Theta_Z = float(np.clip(0.5 * (q75 - q25), 0.10, 1.00))

    states = (y > b_bar).astype(int)
    n00 = int(np.sum((states[:-1] == 0) & (states[1:] == 0)))
    n01 = int(np.sum((states[:-1] == 0) & (states[1:] == 1)))
    n10 = int(np.sum((states[:-1] == 1) & (states[1:] == 0)))
    n11 = int(np.sum((states[:-1] == 1) & (states[1:] == 1)))

    # Laplace-smoothed step transition probabilities
    p01 = (n01 + 1.0) / (n00 + n01 + 2.0)
    p10 = (n10 + 1.0) / (n10 + n11 + 2.0)
    max_q = 0.2 / dt
    q01 = float(np.clip(p01 / dt, 10.0, max_q))
    q10 = float(np.clip(p10 / dt, 10.0, max_q))

    # 5. Regime-conditional leverage correlations rho_0, rho_1
    def _safe_corr(a_arr: np.ndarray, b_arr: np.ndarray, fallback: float) -> float:
        if a_arr.size < 15 or float(np.std(a_arr)) < 1e-12 or float(np.std(b_arr)) < 1e-12:
            return fallback
        c = float(np.corrcoef(a_arr, b_arr)[0, 1])
        return float(np.clip(c, -0.85, 0.85)) if math.isfinite(c) else fallback

    s_prev = states[:-1]
    rho_0 = _safe_corr(rets[s_prev == 0], dy[s_prev == 0], cfg.rho_0)
    rho_1 = _safe_corr(rets[s_prev == 1], dy[s_prev == 1], cfg.rho_1)

    calibrated_cfg = replace(
        cfg,
        V_bar=V_bar,
        b_bar=b_bar,
        a_bar=a_bar,
        xi_bar=xi_bar,
        sigma_obs=sigma_obs,
        Theta_Z=Theta_Z,
        q01=q01,
        q10=q10,
        rho_0=rho_0,
        rho_1=rho_1,
    )
    report = CalibrationReport(
        n_bars=len(df_train),
        V_bar=V_bar,
        b_bar=b_bar,
        a_bar=a_bar,
        xi_bar=xi_bar,
        sigma_obs=sigma_obs,
        Theta_Z=Theta_Z,
        q01=q01,
        q10=q10,
        rho_0=rho_0,
        rho_1=rho_1,
    )
    return calibrated_cfg, report
