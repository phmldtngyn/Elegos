"""Online causal ERI execution engine with RBSDE-aligned excess continuation scoring."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import math
import numpy as np

from althea.basis import BASIS_DIM, compute_basis
from althea.config import ERIConfig, build_regime_params
from althea.estimators import (
    HamiltonFilter,
    PageCUSUMMonitor,
    RSEWMAEstimator,
    RegimeUKF,
    VolMomentAdapter,
)


@dataclass
class TradeState:
    """Dimensionless log-return state of a single open position."""

    is_open: bool = False
    q: int = 0  # Strictly in {-1, 0, +1}
    entry_price: float = 0.0
    bars_held: int = 0
    Pi: float = 0.0  # Cumulative signed log-return since entry
    M: float = 0.0  # Running peak (high-water mark) of signed log-return
    G: float = 0.0  # Giveback from peak: max(M - Pi, 0)
    A: float = 0.0  # Trade age in years

    def open_trade(self, price: float, q: int) -> None:
        if price <= 0.0:
            raise ValueError(f"entry price must be positive, got {price}")
        direction = int(np.sign(q))
        if direction not in (-1, 1):
            raise ValueError(f"trade direction q must be nonzero, got {q}")
        self.is_open = True
        self.q = direction
        self.entry_price = float(price)
        self.bars_held = 0
        self.Pi = 0.0
        self.M = 0.0
        self.G = 0.0
        self.A = 0.0

    def close_trade(self) -> None:
        self.is_open = False
        self.q = 0
        self.entry_price = 0.0
        self.bars_held = 0
        self.Pi = 0.0
        self.M = 0.0
        self.G = 0.0
        self.A = 0.0

    def update(self, H: float, L: float, C: float, C_prev: float, dt: float) -> float:
        """Advance open trade by one bar in log-return space. Returns bar log-return."""
        bar_ret = math.log(C / C_prev)
        if not self.is_open:
            return bar_ret

        pi_prev = self.Pi
        self.Pi = pi_prev + self.q * bar_ret
        self.A += dt
        self.bars_held += 1

        if self.q == 1:
            intrabar_peak = pi_prev + math.log(max(H, C_prev) / C_prev)
        else:
            intrabar_peak = pi_prev + math.log(C_prev / min(L, C_prev))

        self.M = max(self.M, intrabar_peak, self.Pi)
        self.G = max(self.M - self.Pi, 0.0)
        return bar_ret

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_open": self.is_open,
            "q": self.q,
            "entry_price": self.entry_price,
            "bars_held": self.bars_held,
            "Pi": self.Pi,
            "M": self.M,
            "G": self.G,
            "A": self.A,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TradeState":
        return cls(**data)


@dataclass(frozen=True)
class StepOutput:
    """Structured per-bar diagnostic output from ERIEngine.step."""

    x_hat: float
    y_hat: float
    pi1: float
    regime_est: int
    ann_sigma: float
    log_var: float
    z_sigma: float
    g_n: float
    a_star: float
    risk_rate: float
    excess_continuation: float
    eri: float
    exit_signal: bool
    log_lik: float
    cusum_stat: float
    warning: bool
    halt: bool


class ERIEngine:
    """Production causal ERI engine with RBSDE-aligned excess continuation value.

    Under translation-invariant RBSDE (V_tilde = V - Pi):
      - Clean obstacle: Lambda_tilde = -c0
      - Running risk penalty in driver: -Gamma * R_n * dt
      - Expected excess continuation value:
            C_tilde_n = exp(-r * dt) * (beta_n^T @ phi_n) - Gamma * R_n * dt
      - Exit Readout Index:
            ERI_n = C_tilde_n - (-c0) = C_tilde_n + c0
      - Exit when ERI_n <= 0 (while trade is open).
    """

    def __init__(self, cfg: ERIConfig | None = None) -> None:
        self.cfg = cfg or ERIConfig()
        self.regimes = build_regime_params(self.cfg)
        self.rs_est = RSEWMAEstimator(w=self.cfg.rs_w, dt=self.cfg.dt)
        self.ukfs = {
            0: RegimeUKF(self.cfg, self.regimes[0]),
            1: RegimeUKF(self.cfg, self.regimes[1]),
        }
        self.hamilton = HamiltonFilter(self.cfg.q01, self.cfg.q10, self.cfg.dt)
        self.vol_adapter = VolMomentAdapter(
            b_bar=self.cfg.b_bar,
            theta_z=self.cfg.Theta_Z,
            alpha=self.cfg.alpha_ewma_moment,
        )
        self.cusum = PageCUSUMMonitor(
            slack_k=self.cfg.cusum_slack_k,
            warning_h=self.cfg.cusum_warning_h,
            halt_h=self.cfg.cusum_halt_h,
        )
        self.betas: np.ndarray = np.zeros((1, BASIS_DIM), dtype=float)

    def reset_filters(self, keep_cusum_calibration: bool = True) -> None:
        """Reset all stateful filters (required between train calibration and live/test)."""
        self.rs_est.reset()
        self.ukfs[0].reset()
        self.ukfs[1].reset()
        self.hamilton.reset()
        self.vol_adapter.reset()
        if keep_cusum_calibration:
            self.cusum.reset_statistic()
        else:
            self.cusum = PageCUSUMMonitor(
                slack_k=self.cfg.cusum_slack_k,
                warning_h=self.cfg.cusum_warning_h,
                halt_h=self.cfg.cusum_halt_h,
            )

    def load_betas(self, betas: np.ndarray) -> None:
        arr = np.asarray(betas, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != BASIS_DIM:
            raise ValueError(f"Expected betas of shape (T, {BASIS_DIM}), got {arr.shape}")
        self.betas = arr.copy()

    def _get_beta(self, bars_held: int) -> np.ndarray:
        idx = min(max(int(bars_held), 0), self.betas.shape[0] - 1)
        return self.betas[idx]

    def step(
        self,
        O: float,
        H: float,
        L: float,
        C: float,
        C_prev: float,
        trade_state: TradeState,
        q_override: int | None = None,
    ) -> StepOutput:
        q_eff = float(np.sign(q_override)) if q_override is not None else float(trade_state.q)
        ann_sigma, _, log_var = self.rs_est.update(O, H, L, C)
        bar_ret = trade_state.update(H, L, C, C_prev, self.cfg.dt)

        g_n = (
            float(np.clip(trade_state.G / (trade_state.M + self.cfg.eps_g), 0.0, 1.0))
            if trade_state.is_open and trade_state.M > self.cfg.eps_g
            else 0.0
        )

        # Dimensionless observation: [signed log-return, annualized log-variance]
        obs = np.array([q_eff * bar_ret, log_var], dtype=float)

        x0, _, ll0, llv0 = self.ukfs[0].update(obs, q_eff)
        x1, _, ll1, llv1 = self.ukfs[1].update(obs, q_eff)
        log_liks = np.array([ll0, ll1], dtype=float)

        # Exact predictive prior pi_pred = P^T @ pi_{t-1} for marginal volatility log-likelihood
        pi_pred = self.hamilton.P_mat.T @ self.hamilton.pi
        pi, _ = self.hamilton.update(log_liks)
        x_hat = float(pi[0] * x0[0] + pi[1] * x1[0])
        y_hat = float(pi[0] * x0[1] + pi[1] * x1[1])
        pi1 = float(pi[1])

        max_llv = max(llv0, llv1)
        ll_vol_combined = max_llv + math.log(
            max(
                float(pi_pred[0]) * math.exp(max(llv0 - max_llv, -500.0))
                + float(pi_pred[1]) * math.exp(max(llv1 - max_llv, -500.0)),
                1e-300,
            )
        )
        ll_combined = ll_vol_combined
        cusum_status = self.cusum.update(ll_combined)
        regime_est = 1 if pi1 > 0.5 else 0

        if not cusum_status.halt:
            self.vol_adapter.update(log_var, pi1, freeze=cusum_status.warning)

        z_sigma = self.vol_adapter.standardize(log_var, regime_est)
        a_star = self.regimes[regime_est].kappa * trade_state.A

        # Running risk penalty rate R_n >= 0 (clips negative z_sigma so calm vol doesn't subsidize risk)
        risk_rate = (
            self.cfg.omega_G * g_n
            + self.cfg.omega_sigma * max(z_sigma, 0.0)
            + self.cfg.omega_A * a_star
        )

        phi = compute_basis(
            x_hat=x_hat,
            y_hat=y_hat,
            pi1=pi1,
            g_n=g_n,
            z_sigma=z_sigma,
            a_star=a_star,
            eta_max=self.cfg.eta_max,
        )
        beta = self._get_beta(trade_state.bars_held)
        discount = math.exp(-self.cfg.r * self.cfg.dt)

        # RBSDE excess continuation value minus one-step running risk cost
        excess_cont = discount * float(beta @ phi) - self.cfg.Gamma * risk_rate * self.cfg.dt
        # Clean obstacle in excess value is -c0, so ERI = excess_cont - (-c0) = excess_cont + c0
        eri_val = excess_cont + self.cfg.c0
        exit_signal = bool(trade_state.is_open and eri_val <= 0.0)

        return StepOutput(
            x_hat=x_hat,
            y_hat=y_hat,
            pi1=pi1,
            regime_est=regime_est,
            ann_sigma=ann_sigma,
            log_var=log_var,
            z_sigma=z_sigma,
            g_n=g_n,
            a_star=a_star,
            risk_rate=risk_rate,
            excess_continuation=excess_cont,
            eri=eri_val,
            exit_signal=exit_signal,
            log_lik=ll_combined,
            cusum_stat=cusum_status.statistic,
            warning=cusum_status.warning,
            halt=cusum_status.halt,
        )

    def checkpoint(self) -> dict[str, Any]:
        """Serialize full filter state for live crash-recovery."""
        return {
            "rs_est": self.rs_est.to_dict(),
            "ukf_0": self.ukfs[0].to_dict(),
            "ukf_1": self.ukfs[1].to_dict(),
            "hamilton": self.hamilton.to_dict(),
            "vol_adapter": self.vol_adapter.to_dict(),
            "cusum": self.cusum.to_dict(),
            "betas": self.betas.tolist(),
        }

    def restore(self, state: dict[str, Any]) -> None:
        """Restore full filter state from checkpoint."""
        self.rs_est.load_dict(state["rs_est"])
        self.ukfs[0].load_dict(state["ukf_0"])
        self.ukfs[1].load_dict(state["ukf_1"])
        self.hamilton.load_dict(state["hamilton"])
        self.vol_adapter.load_dict(state["vol_adapter"])
        self.cusum.load_dict(state["cusum"])
        self.load_betas(np.asarray(state["betas"], dtype=float))
