"""Immutable configuration and regime parameter builders for ERI v4.0."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any
import math


@dataclass(frozen=True)
class ERIConfig:
    """Validated hyperparameters for ERI in dimensionless log-return space.

    Default ``bars_per_year = 365 * 288`` corresponds to 5-minute 24/7 crypto bars.
    For US equities (5m), pass ``bars_per_year = 252 * 78``.
    """

    # Time grid
    bars_per_year: int = 365 * 288  # 105,120 5-minute bars/year (24/7 crypto)
    r: float = 0.0  # Annualized risk-free rate

    # Signal & regime dynamics (annualized units)
    theta_E_pct: float = 0.10
    Theta_H: float = 12.0 / (365 * 288)  # Alpha half-life in years (12 bars)
    Theta_Z: float = 0.30
    q01: float = 0.005 * (365 * 288)  # Annualized transition intensity 0 -> 1
    q10: float = 0.005 * (365 * 288)  # Annualized transition intensity 1 -> 0

    # RBSDE running risk penalty & transaction cost (log-return units)
    Gamma: float = 0.50  # Annualized running risk-penalty scale
    omega_G: float = 0.50
    omega_sigma: float = 0.30
    omega_A: float = 0.20
    cost_bps: float = 10.0  # Round-trip/exit cost in basis points (10 bps = 0.001)
    beta_pnl: float = 1.0

    # Rogers-Satchell EWMA & UKF parameters
    rs_w: int = 12
    alpha_ukf: float = 1e-2
    beta_ukf: float = 2.0
    kappa_ukf: float = 0.0
    V_bar: float = 0.36  # Baseline annualized variance (sigma ~ 60% ann. for BTC)
    sigma_e2_ratio: float = 0.10
    sigma_obs: float = 0.40  # Measurement noise std on log-variance ln(V)

    # Stochastic log-variance OU parameters (annualized)
    rho_1: float = -0.20
    rho_0: float = 0.30
    a_bar: float = 20.0  # Log-variance mean-reversion speed (1/year)
    xi_bar: float = 1.50  # Vol-of-log-variance (1/sqrt(year))
    b_bar: float = -1.02  # Baseline ln(V_bar) ~= ln(0.36)

    # Online adaptation & Page's CUSUM drift monitor
    alpha_ewma_moment: float = 0.002
    eta_max: float = 3.0
    cusum_slack_k: float = 0.5  # Reference allowance k in std units
    cusum_warning_h: float = 5.0  # Warning threshold h (in std units)
    cusum_halt_h: float = 10.0  # Halt threshold (in std units)

    # Regression & numerical guards
    ridge_lambda: float = 1e-3
    eps_g: float = 1e-6

    def __post_init__(self) -> None:
        if self.bars_per_year <= 0:
            raise ValueError("bars_per_year must be positive")
        if self.rs_w < 1:
            raise ValueError("rs_w must be >= 1")
        if self.V_bar <= 0:
            raise ValueError("V_bar must be positive")
        if not (-1.0 < self.rho_0 < 1.0 and -1.0 < self.rho_1 < 1.0):
            raise ValueError("rho_0 and rho_1 must lie strictly in (-1, 1)")
        if self.cost_bps < 0:
            raise ValueError("cost_bps must be non-negative")
        if self.Theta_H <= 0:
            raise ValueError("Theta_H must be positive")
        if self.cusum_halt_h < self.cusum_warning_h:
            raise ValueError("cusum_halt_h must be >= cusum_warning_h")

    @property
    def dt(self) -> float:
        return 1.0 / float(self.bars_per_year)

    @property
    def c0(self) -> float:
        """Exit transaction cost in dimensionless log-return units."""
        return self.cost_bps * 1e-4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RegimeParams:
    """Derived continuous-time parameters for regime z in {0, 1}."""

    regime: int
    sign: float
    kappa: float
    alpha_eq: float
    a: float
    xi: float
    b: float
    rho: float


def build_regime_params(cfg: ERIConfig) -> dict[int, RegimeParams]:
    """Construct parameters for both regimes z=0 (adverse) and z=1 (favorable)."""
    regimes: dict[int, RegimeParams] = {}
    base_kappa = math.log(2.0) / cfg.Theta_H
    # Dimensionless annualized drift equilibrium proportional to sqrt(V_bar)
    base_alpha = (cfg.theta_E_pct * math.sqrt(cfg.V_bar)) / max(cfg.beta_pnl, 1e-8)

    for z in (0, 1):
        s_z = 1.0 if z == 1 else -1.0
        scale = math.exp(-s_z * cfg.Theta_Z)
        regimes[z] = RegimeParams(
            regime=z,
            sign=s_z,
            kappa=base_kappa * scale,
            alpha_eq=base_alpha * s_z,
            a=cfg.a_bar * scale,
            xi=cfg.xi_bar * scale,
            b=cfg.b_bar + s_z * cfg.Theta_Z,
            rho=cfg.rho_1 if z == 1 else cfg.rho_0,
        )
    return regimes
