"""Strictly causal directed contagion graph B(t), coverage q(t), and L_in^{-1} 1."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DirectedGraphState:
    """Snapshot of the directed contagion network computed over a causal return window."""

    B: np.ndarray        # (n, n) directed transmission matrix in [0, 1), zero diagonal
    q_mean: float        # Mean off-diagonal directed coverage in [0, 1)
    q_frac50: float      # Fraction of off-diagonal edges > 0.50
    v_in: np.ndarray     # (n,) in-degree contagion vulnerability v = L_in^{-1} 1 > 0


def compute_directed_graph(ret_win: np.ndarray) -> DirectedGraphState:
    """Compute strictly causal directed contagion matrix B and operator L_in = 2nI - diag(beta_in) - B^T.

    For asset pair (i, j) with i != j:
      beta_{j->i} = Cov(r_i, r_j) / Var(r_j)
      B[i, j]     = tanh(max(0, beta_{j->i}) * max(0, corr(r_i, r_j)))

    Because B[i, j] in [0, 1) and B[i, i] = 0, L_in is a strictly diagonally dominant M-matrix,
    guaranteeing invertibility and non-negativity L_in^{-1} >= 0.
    """
    arr = np.asarray(ret_win, dtype=float)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError("ret_win must be a 2D array with at least 2 rows")
    n = arr.shape[1]
    if n == 1:
        return DirectedGraphState(
            B=np.zeros((1, 1), dtype=float),
            q_mean=0.0,
            q_frac50=0.0,
            v_in=np.array([0.5], dtype=float),
        )

    cov = np.cov(arr, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    var = np.maximum(np.diag(cov), 1e-12)
    std = np.sqrt(var)
    corr = np.clip(cov / np.outer(std, std), -1.0, 1.0)

    # Directed shock transmission j -> i
    beta = cov / var[None, :]
    raw = np.maximum(0.0, beta) * np.maximum(0.0, corr)
    B = np.tanh(raw)
    np.fill_diagonal(B, 0.0)

    off_mask = ~np.eye(n, dtype=bool)
    q_mean = float(B[off_mask].mean())
    q_frac50 = float((B[off_mask] > 0.50).mean())

    beta_in = B.sum(axis=1)
    L_in = (2.0 * n) * np.eye(n) - np.diag(beta_in) - B.T
    v_in = np.linalg.solve(L_in, np.ones(n, dtype=float))
    return DirectedGraphState(B=B, q_mean=q_mean, q_frac50=q_frac50, v_in=v_in)
