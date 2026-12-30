"""Causally filtered estimators: Rogers-Satchell EWMA, UKF, Hamilton, Moments, Page CUSUM."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np

from althea.config import ERIConfig, RegimeParams


def rogers_satchell(O: float, H: float, L: float, C: float) -> float:
    """Single-bar Rogers-Satchell variance estimator (drift-independent, >= 0)."""
    if min(O, H, L, C) <= 0.0:
        raise ValueError(f"OHLC prices must be strictly positive, got {(O, H, L, C)}")
    if H < max(O, C) or L > min(O, C):
        # Guard against minor exchange feed anomalies without crashing live loops
        H = max(H, O, C)
        L = min(L, O, C)
    rs = math.log(H / C) * math.log(H / O) + math.log(L / C) * math.log(L / O)
    return max(rs, 0.0)


class RSEWMAEstimator:
    """EWMA smoother over Rogers-Satchell per-bar variance.

    Returns annualized variance V_hat, annualized volatility sigma_hat,
    and annualized log-variance log_var = ln(V_hat) so UKF observation matches Y = ln(V).
    """

    def __init__(self, w: int, dt: float, min_var: float = 1e-12) -> None:
        self.w = w
        self.dt = dt
        self.min_var = min_var
        self.lam = 1.0 - 2.0 / (w + 1.0)
        self.iv_ewma: float | None = None

    def reset(self) -> None:
        self.iv_ewma = None

    def update(self, O: float, H: float, L: float, C: float) -> tuple[float, float, float]:
        rs = rogers_satchell(O, H, L, C)
        if self.iv_ewma is None:
            self.iv_ewma = rs
        else:
            self.iv_ewma = (1.0 - self.lam) * rs + self.lam * self.iv_ewma
        ann_var = max(self.iv_ewma / self.dt, self.min_var)
        ann_sigma = math.sqrt(ann_var)
        log_var = math.log(ann_var)
        return ann_sigma, ann_var, log_var

    def to_dict(self) -> dict[str, Any]:
        return {"iv_ewma": self.iv_ewma}

    def load_dict(self, state: dict[str, Any]) -> None:
        self.iv_ewma = state["iv_ewma"]


def _ensure_psd(mat: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Symmetrize and project a small 2x2 matrix to strictly positive definite."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    return (eigvecs * eigvals) @ eigvecs.T


class RegimeUKF:
    """Unscented Kalman Filter for hidden state x = [X (drift), Y = ln(V) (log-variance)].

    Fixes over legacy implementation:
    - Observation h_1(x) = Y matches obs_1 = ln(V_hat) (eliminates factor-of-2 bias).
    - Observation sigma points are computed from propagated/predicted state sigmas_f
      (consistent cross-covariance P_xo).
    - PSD projection via eigendecomposition prevents Cholesky/inversion failures.
    """

    def __init__(self, cfg: ERIConfig, rp: RegimeParams) -> None:
        self.cfg = cfg
        self.rp = rp
        self.n = 2
        self.dt = cfg.dt

        self.sigma_e2 = cfg.V_bar * cfg.sigma_e2_ratio
        self.sigma_obs2 = cfg.sigma_obs ** 2
        self.v_min = max(self.sigma_e2, 1e-8)

        # Merwe scaled sigma-point weights
        self.lam = (cfg.alpha_ukf ** 2) * (self.n + cfg.kappa_ukf) - self.n
        denom = self.n + self.lam
        self.wm = np.full(2 * self.n + 1, 1.0 / (2.0 * denom), dtype=float)
        self.wc = np.full(2 * self.n + 1, 1.0 / (2.0 * denom), dtype=float)
        self.wm[0] = self.lam / denom
        self.wc[0] = self.lam / denom + (1.0 - cfg.alpha_ukf ** 2 + cfg.beta_ukf)

        self.reset()

    def reset(self) -> None:
        self.x = np.array([self.rp.alpha_eq, self.rp.b], dtype=float)
        self.P = np.diag([max(10.0 * self.sigma_e2, 1e-4), 0.5]).astype(float)

    def _sigma_points(self, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        scale = self.n + self.lam
        P_reg = _ensure_psd(cov, eps=1e-10)
        try:
            L = np.linalg.cholesky(scale * P_reg)
        except np.linalg.LinAlgError:
            L = np.diag(np.sqrt(np.maximum(np.diag(scale * P_reg), 1e-12)))

        sigmas = np.empty((2 * self.n + 1, self.n), dtype=float)
        sigmas[0] = mean
        for i in range(self.n):
            col = L[:, i]
            sigmas[1 + i] = mean + col
            sigmas[1 + self.n + i] = mean - col
        return sigmas

    def _f(self, state: np.ndarray) -> np.ndarray:
        # Exact OU discrete-time mean transition (more stable than Euler for large kappa*dt)
        X, Y = float(state[0]), float(state[1])
        e_k = math.exp(-self.rp.kappa * self.dt)
        e_a = math.exp(-self.rp.a * self.dt)
        X_new = self.rp.alpha_eq + (X - self.rp.alpha_eq) * e_k
        Y_new = self.rp.b + (Y - self.rp.b) * e_a
        return np.array([X_new, np.clip(Y_new, -15.0, 15.0)], dtype=float)

    def _Q(self, y_prev: float) -> np.ndarray:
        v_prev = max(math.exp(float(np.clip(y_prev, -15.0, 15.0))), self.v_min)
        cov_xy = self.rp.rho * self.rp.xi * math.sqrt(v_prev)
        Q = self.dt * np.array(
            [[v_prev, cov_xy], [cov_xy, self.rp.xi ** 2]],
            dtype=float,
        )
        return _ensure_psd(Q, eps=1e-12)

    def _h(self, state: np.ndarray, q: float) -> np.ndarray:
        # obs_0 = q * r_t (signed log-return), obs_1 = ln(V_t) = Y_t
        X, Y = float(state[0]), float(state[1])
        return np.array([q * self.cfg.beta_pnl * X * self.dt, Y], dtype=float)

    def _R(self, y_pred: float, q: float) -> np.ndarray:
        # Return observation noise scales with instantaneous variance V_t * dt when in trade
        v_pred = max(math.exp(float(np.clip(y_pred, -15.0, 15.0))), self.v_min)
        r00 = (v_pred + self.sigma_e2) * self.dt if q != 0.0 else self.sigma_e2 * self.dt
        return np.diag([max(r00, 1e-12), self.sigma_obs2]).astype(float)

    def update(self, obs: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray, float, float]:
        # 1. Time update (predict)
        sigmas = self._sigma_points(self.x, self.P)
        sigmas_f = np.array([self._f(s) for s in sigmas], dtype=float)
        x_pred = np.sum(self.wm[:, None] * sigmas_f, axis=0)
        dx_f = sigmas_f - x_pred[None, :]
        P_pred = self._Q(float(self.x[1])) + (dx_f.T * self.wc) @ dx_f
        P_pred = _ensure_psd(P_pred, eps=1e-10)

        # 2. Measurement update using predicted sigma points (consistent with x_pred, P_pred)
        sigmas_pred = self._sigma_points(x_pred, P_pred)
        sigmas_h = np.array([self._h(s, q) for s in sigmas_pred], dtype=float)
        o_pred = np.sum(self.wm[:, None] * sigmas_h, axis=0)
        do_h = sigmas_h - o_pred[None, :]
        dx_p = sigmas_pred - x_pred[None, :]

        R = self._R(float(x_pred[1]), q)
        P_oo = _ensure_psd(R + (do_h.T * self.wc) @ do_h, eps=1e-10)
        P_xo = (dx_p.T * self.wc) @ do_h

        # 3. Kalman gain & state update
        P_oo_inv = np.linalg.inv(P_oo)
        K = P_xo @ P_oo_inv
        innov = obs - o_pred
        self.x = x_pred + K @ innov
        self.x[1] = float(np.clip(self.x[1], -15.0, 15.0))
        self.P = _ensure_psd(P_pred - K @ P_oo @ K.T, eps=1e-10)

        # 4. Multivariate Gaussian log-likelihood
        sign, logdet = np.linalg.slogdet(P_oo)
        if sign <= 0:
            logdet = math.log(max(float(np.linalg.det(P_oo)), 1e-300))
        quad = float(innov.T @ P_oo_inv @ innov)
        log_lik = -0.5 * (logdet + quad + self.n * math.log(2.0 * math.pi))

        # Position-invariant 1D marginal log-likelihood on log-variance for CUSUM health monitoring
        var_oo = max(float(P_oo[1, 1]), 1e-12)
        innov_v = float(innov[1])
        log_lik_vol = -0.5 * (math.log(var_oo) + (innov_v * innov_v) / var_oo + math.log(2.0 * math.pi))
        return self.x.copy(), self.P.copy(), float(log_lik), float(log_lik_vol)

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x.tolist(), "P": self.P.tolist()}

    def load_dict(self, state: dict[str, Any]) -> None:
        self.x = np.asarray(state["x"], dtype=float)
        self.P = np.asarray(state["P"], dtype=float)


class HamiltonFilter:
    """Two-regime discrete-time Markov filter with log-sum-exp stability."""

    def __init__(self, q01: float, q10: float, dt: float) -> None:
        self.q01 = q01
        self.q10 = q10
        self.dt = dt
        self.P_mat = self._transition_matrix()
        self.reset()

    def _transition_matrix(self) -> np.ndarray:
        # Exact continuous-time 2-state Markov transition matrix exp(Q * dt)
        total = self.q01 + self.q10
        if total <= 1e-12:
            return np.eye(2, dtype=float)
        decay = math.exp(-total * self.dt)
        p01 = (self.q01 / total) * (1.0 - decay)
        p10 = (self.q10 / total) * (1.0 - decay)
        return np.array([[1.0 - p01, p01], [p10, 1.0 - p10]], dtype=float)

    def reset(self) -> None:
        total = self.q01 + self.q10
        pi1 = self.q01 / total if total > 0 else 0.5
        self.pi = np.array([1.0 - pi1, pi1], dtype=float)

    def update(self, log_liks: np.ndarray) -> tuple[np.ndarray, float]:
        pi_pred = self.P_mat.T @ self.pi
        max_ll = float(np.max(log_liks))
        scaled_liks = np.exp(np.clip(log_liks - max_ll, -500.0, 0.0))
        joint = scaled_liks * pi_pred
        total = float(np.sum(joint))
        if total <= 1e-300:
            self.pi = pi_pred
            log_lik_combined = max_ll - 500.0
        else:
            self.pi = np.clip(joint / total, 1e-6, 1.0 - 1e-6)
            self.pi /= float(np.sum(self.pi))
            log_lik_combined = max_ll + math.log(total)
        return self.pi.copy(), float(log_lik_combined)

    def to_dict(self) -> dict[str, Any]:
        return {"pi": self.pi.tolist()}

    def load_dict(self, state: dict[str, Any]) -> None:
        self.pi = np.asarray(state["pi"], dtype=float)


class VolMomentAdapter:
    """Online EWMA mean/std tracker for annualized log-variance per regime."""

    def __init__(self, b_bar: float, theta_z: float, alpha: float, min_std: float = 0.15) -> None:
        self.b_bar = b_bar
        self.theta_z = theta_z
        self.alpha = alpha
        self.min_std = min_std
        self.reset()

    def reset(self) -> None:
        self.mu = np.array([self.b_bar - self.theta_z, self.b_bar + self.theta_z], dtype=float)
        self.var = np.array([0.25, 0.25], dtype=float)

    def update(self, log_var: float, pi1: float, freeze: bool = False) -> None:
        if freeze:
            return
        weights = (1.0 - pi1, pi1)
        for z in (0, 1):
            eff = self.alpha * weights[z]
            diff = log_var - self.mu[z]
            self.mu[z] = (1.0 - eff) * self.mu[z] + eff * log_var
            self.var[z] = (1.0 - eff) * self.var[z] + eff * (diff ** 2)

    def standardize(self, log_var: float, regime: int) -> float:
        std = max(math.sqrt(max(float(self.var[regime]), 0.0)), self.min_std)
        return float(np.clip((log_var - float(self.mu[regime])) / std, -5.0, 5.0))

    def to_dict(self) -> dict[str, Any]:
        return {"mu": self.mu.tolist(), "var": self.var.tolist()}

    def load_dict(self, state: dict[str, Any]) -> None:
        self.mu = np.asarray(state["mu"], dtype=float)
        self.var = np.asarray(state["var"], dtype=float)


@dataclass(frozen=True)
class CUSUMStatus:
    statistic: float
    warning: bool
    halt: bool


class PageCUSUMMonitor:
    """One-sided Page's CUSUM detecting persistent log-likelihood degradation.

    S_t = max(0, S_{t-1} + ((mu_0 - ll_t) / std_0) - k)
    """

    def __init__(
        self,
        slack_k: float = 0.5,
        warning_h: float = 5.0,
        halt_h: float = 10.0,
        max_s: float | None = None,
    ) -> None:
        self.slack_k = slack_k
        self.warning_h = warning_h
        self.halt_h = halt_h
        self.max_s = float(max_s) if max_s is not None else 2.0 * halt_h
        self.mu_0: float | None = None
        self.std_0: float | None = None
        self.s_stat: float = 0.0

    def reset_statistic(self) -> None:
        self.s_stat = 0.0

    def calibrate(self, train_log_liks: np.ndarray) -> tuple[float, float]:
        arr = np.asarray(train_log_liks, dtype=float)
        if arr.size < 10:
            raise ValueError("Need at least 10 log-likelihood observations to calibrate CUSUM")
        # Robust location/scale via median & MAD to avoid warmup outlier distortion
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        robust_std = max(1.4826 * mad, float(np.std(arr)), 1e-3)
        self.mu_0 = med
        self.std_0 = robust_std
        self.s_stat = 0.0
        return self.mu_0, self.std_0

    def update(self, log_lik: float) -> CUSUMStatus:
        if self.mu_0 is None or self.std_0 is None:
            return CUSUMStatus(statistic=0.0, warning=False, halt=False)
        z_drop = (self.mu_0 - log_lik) / self.std_0
        self.s_stat = min(max(0.0, self.s_stat + z_drop - self.slack_k), self.max_s)
        return CUSUMStatus(
            statistic=self.s_stat,
            warning=self.s_stat >= self.warning_h,
            halt=self.s_stat >= self.halt_h,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mu_0": self.mu_0,
            "std_0": self.std_0,
            "s_stat": self.s_stat,
        }

    def load_dict(self, state: dict[str, Any]) -> None:
        self.mu_0 = state["mu_0"]
        self.std_0 = state["std_0"]
        self.s_stat = float(state["s_stat"])
