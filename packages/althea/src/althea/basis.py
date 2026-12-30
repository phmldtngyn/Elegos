"""Feature basis expansion for RBSDE / Longstaff-Schwartz continuation regression."""
from __future__ import annotations

import math
import numpy as np

BASIS_DIM = 12


def compute_basis(
    x_hat: float,
    y_hat: float,
    pi1: float,
    g_n: float,
    z_sigma: float,
    a_star: float,
    eta_max: float = 3.0,
) -> np.ndarray:
    """Map filtered state into a 12-dimensional bounded polynomial basis.

    Args:
        x_hat: Filtered annualized drift/alpha.
        y_hat: Filtered annualized log-variance ln(V).
        pi1: Posterior probability of favorable regime z=1.
        g_n: Normalized drawdown/giveback from trade peak in [0, 1].
        z_sigma: Standardized log-variance shock in [-5, 5].
        a_star: Normalized trade age kappa * A (clipped to [0, 10]).
        eta_max: Symmetric clip bound on instantaneous Sharpe ratio eta.
    """
    v_hat = math.exp(float(np.clip(y_hat, -15.0, 15.0)))
    eta = float(np.clip(x_hat / math.sqrt(max(v_hat, 1e-12)), -eta_max, eta_max))
    g = float(np.clip(g_n, 0.0, 1.0))
    zs = float(np.clip(z_sigma, -5.0, 5.0))
    a = float(np.clip(a_star, 0.0, 10.0))
    p1 = float(np.clip(pi1, 0.0, 1.0))

    return np.array(
        [
            1.0,
            eta,
            eta * eta,
            g,
            g * g,
            zs,
            zs * zs,
            a,
            p1,
            eta * g,
            g * zs,
            eta * p1,
        ],
        dtype=float,
    )
