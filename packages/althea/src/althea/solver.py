"""RBSDE / Pathwise Longstaff-Schwartz solver in dimensionless log-return space."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from althea.basis import BASIS_DIM, compute_basis
from althea.config import ERIConfig, build_regime_params
from althea.estimators import HamiltonFilter, RegimeUKF, VolMomentAdapter



def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Closed-form L2-regularized least squares without intercept."""
    gram = X.T @ X + alpha * np.eye(X.shape[1], dtype=float)
    rhs = X.T @ y
    try:
        return np.linalg.solve(gram, rhs).astype(float)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0].astype(float)


@dataclass(frozen=True)
class TrainedPolicy:
    """Trained time-indexed RBSDE continuation coefficients."""

    betas: np.ndarray  # Shape (T_bars, BASIS_DIM)
    horizon_bars: int
    n_paths: int
    seed: int


def train_rbsde_coefficients(
    cfg: ERIConfig,
    n_paths: int = 1000,
    horizon_bars: int = 120,
    seed: int = 42,
    symmetric_q: bool = True,
) -> TrainedPolicy:
    """Solve the translation-invariant RBSDE via pathwise Longstaff-Schwartz.

    Key mathematical properties:
    - Simulated entirely in log-return space (completely invariant to asset price level).
    - Uses exact excess value V_tilde_n = V_n - Pi_n, so the liquidation obstacle is
      constant (-c0) and the running risk cost (-Gamma * R_n * dt) enters the driver.
    - Pathwise backward update:
          if (-c0) >= C_hat_n:
              V_tilde_next = -c0
          else:
              V_tilde_next = exp(-r*dt) * (V_tilde_next + delta_Pi_{n+1}) - Gamma * R_n * dt
      eliminating the upward regression bias of max(Lambda_n, C_hat_n).
    """
    if n_paths < 20:
        raise ValueError("n_paths must be >= 20 for stable Ridge regression")
    if horizon_bars < 3:
        raise ValueError("horizon_bars must be >= 3")

    rng = np.random.default_rng(seed)
    regimes = build_regime_params(cfg)
    dt = cfg.dt
    sqrt_dt = math.sqrt(dt)
    discount = math.exp(-cfg.r * dt)

    total_q = cfg.q01 + cfg.q10
    pi1_stat = cfg.q01 / total_q if total_q > 0 else 0.5
    decay_q = math.exp(-total_q * dt)
    p01_step = (cfg.q01 / total_q) * (1.0 - decay_q) if total_q > 0 else 0.0
    p10_step = (cfg.q10 / total_q) * (1.0 - decay_q) if total_q > 0 else 0.0

    all_phi = np.zeros((horizon_bars, n_paths, BASIS_DIM), dtype=float)
    all_risk_cost = np.zeros((horizon_bars, n_paths), dtype=float)
    all_signed_ret = np.zeros((horizon_bars, n_paths), dtype=float)

    sigma_e = math.sqrt(cfg.V_bar * cfg.sigma_e2_ratio)

    for i in range(n_paths):
        q = int(rng.choice([-1, 1])) if symmetric_q else 1
        z = 1 if rng.random() < pi1_stat else 0
        rp = regimes[z]

        X = float(rng.normal(rp.alpha_eq, max(sigma_e, 1e-3)))
        Y = float(np.clip(rng.normal(rp.b, 0.5), -10.0, 10.0))

        Pi = 0.0
        M = 0.0
        A = 0.0

        ukfs = {0: RegimeUKF(cfg, regimes[0]), 1: RegimeUKF(cfg, regimes[1])}
        ham = HamiltonFilter(cfg.q01, cfg.q10, dt)
        vol_ad = VolMomentAdapter(cfg.b_bar, cfg.Theta_Z, cfg.alpha_ewma_moment)

        for n in range(horizon_bars):
            rp = regimes[z]
            V = max(math.exp(float(np.clip(Y, -15.0, 15.0))), 1e-8)
            sqrt_V = math.sqrt(V)

            eps_r = float(rng.standard_normal())
            eps_x = float(rng.standard_normal())
            eps_y_raw = float(rng.standard_normal())
            eps_y = rp.rho * eps_x + math.sqrt(max(1.0 - rp.rho ** 2, 0.0)) * eps_y_raw

            # Dimensionless bar log-return & signed trade return
            bar_ret = cfg.beta_pnl * X * dt + sqrt_V * sqrt_dt * eps_r
            signed_ret = q * bar_ret
            Pi += signed_ret
            M = max(M, Pi)
            G = max(M - Pi, 0.0)
            A += dt

            # State transition (OU exact mean + diffusion)
            e_k = math.exp(-rp.kappa * dt)
            e_a = math.exp(-rp.a * dt)
            X = rp.alpha_eq + (X - rp.alpha_eq) * e_k + sqrt_V * sqrt_dt * eps_x
            Y = float(np.clip(rp.b + (Y - rp.b) * e_a + rp.xi * sqrt_dt * eps_y, -15.0, 15.0))

            # Markov regime switch
            u = rng.random()
            if z == 0 and u < p01_step:
                z = 1
            elif z == 1 and u < p10_step:
                z = 0

            # Noisy observations aligned with Y = ln(V)
            log_var_obs = Y + float(rng.normal(0.0, cfg.sigma_obs))
            ret_obs = signed_ret + float(rng.normal(0.0, sigma_e * sqrt_dt))
            obs = np.array([ret_obs, log_var_obs], dtype=float)

            x0, _, ll0, _ = ukfs[0].update(obs, float(q))
            x1, _, ll1, _ = ukfs[1].update(obs, float(q))
            pi, _ = ham.update(np.array([ll0, ll1], dtype=float))

            x_hat = float(pi[0] * x0[0] + pi[1] * x1[0])
            y_hat = float(pi[0] * x0[1] + pi[1] * x1[1])
            pi1 = float(pi[1])
            regime_est = 1 if pi1 > 0.5 else 0

            vol_ad.update(log_var_obs, pi1, freeze=False)
            z_sigma = vol_ad.standardize(log_var_obs, regime_est)
            g_n = float(np.clip(G / (M + cfg.eps_g), 0.0, 1.0)) if M > cfg.eps_g else 0.0
            a_star = regimes[regime_est].kappa * A

            risk_rate = (
                cfg.omega_G * g_n
                + cfg.omega_sigma * max(z_sigma, 0.0)
                + cfg.omega_A * a_star
            )

            all_phi[n, i] = compute_basis(
                x_hat=x_hat,
                y_hat=y_hat,
                pi1=pi1,
                g_n=g_n,
                z_sigma=z_sigma,
                a_star=a_star,
                eta_max=cfg.eta_max,
            )
            all_risk_cost[n, i] = cfg.Gamma * risk_rate * dt
            all_signed_ret[n, i] = signed_ret

    # Backward induction for excess value V_tilde_n = V_n - Pi_n
    # Terminal boundary: forced exit at horizon -> excess value = -c0
    betas = np.zeros((horizon_bars, BASIS_DIM), dtype=float)
    v_tilde = np.full(n_paths, -cfg.c0, dtype=float)

    for n in range(horizon_bars - 2, -1, -1):
        # Realized continuation value from holding one more bar (n -> n+1)
        realized_cont = discount * (v_tilde + all_signed_ret[n + 1])
        X_mat = all_phi[n]
        beta_n = _fit_ridge(X_mat, realized_cont, cfg.ridge_lambda)
        betas[n] = beta_n

        # Predicted excess continuation net of one-step RBSDE running risk penalty
        c_hat = discount * (X_mat @ beta_n) - all_risk_cost[n]

        # Pathwise Longstaff-Schwartz decision (no upward bias from max(Lambda, C_hat))
        stop_mask = (-cfg.c0) >= c_hat
        v_tilde = np.where(stop_mask, -cfg.c0, realized_cont - all_risk_cost[n])

    return TrainedPolicy(betas=betas, horizon_bars=horizon_bars, n_paths=n_paths, seed=seed)
