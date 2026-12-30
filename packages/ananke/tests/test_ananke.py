"""Unit & invariant test suite for Ananke v1.0."""
from __future__ import annotations

import json
import math
import unittest
import numpy as np
import pandas as pd

from ananke import (
    AnankeAllocator,
    AnankeConfig,
    TradeReceipt,
    compute_directed_graph,
)


def _make_synthetic_panel(n_bars: int = 420, n_assets: int = 4, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="4h", tz="UTC")
    # Common factor + idiosyncratic shocks to create realistic directed beta asymmetry
    factor = rng.normal(0.0005, 0.012, size=n_bars)
    betas = np.linspace(0.8, 1.8, n_assets)
    panel: dict[str, pd.DataFrame] = {}
    for j in range(n_assets):
        eps = rng.normal(0.0, 0.008 * (1.0 + 0.2 * j), size=n_bars)
        lr = betas[j] * factor + eps
        close = 100.0 * np.exp(np.cumsum(lr))
        open_ = np.r_[100.0, close[:-1]]
        high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=n_bars))
        low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=n_bars))
        panel[f"COIN{j}"] = pd.DataFrame(
            {"open": open_, "high": high, "low": low, "close": close, "volume": 1000.0},
            index=idx,
        )
    return panel


class TestAnankeV1(unittest.TestCase):
    def test_01_config_validation_and_presets(self) -> None:
        c = AnankeConfig.canonical_r1()
        self.assertTrue(c.use_r1_brake)
        self.assertEqual(c.q_thresh, 0.50)
        self.assertEqual(c.r_min, 0.50)
        self.assertIsNone(c.heat_cap)

        c2 = AnankeConfig.r1_with_heat_cap(4.0)
        self.assertEqual(c2.heat_cap, 4.0)

        with self.assertRaises(ValueError):
            AnankeConfig(q_thresh=0.70, q_ceil=0.60)
        with self.assertRaises(ValueError):
            AnankeConfig(r_min=0.0)
        with self.assertRaises(ValueError):
            AnankeConfig(heat_cap=0.9)

    def test_02_directed_graph_m_matrix_invariants(self) -> None:
        rng = np.random.default_rng(123)
        f = rng.normal(0.0, 0.01, size=(200, 1))
        # Asset 0 is low-vol leader; Asset 1 is high-vol follower
        r0 = f[:, 0] + rng.normal(0.0, 0.003, size=200)
        r1 = 2.0 * f[:, 0] + rng.normal(0.0, 0.006, size=200)
        r2 = 1.5 * f[:, 0] + rng.normal(0.0, 0.005, size=200)
        g = compute_directed_graph(np.column_stack([r0, r1, r2]))

        self.assertEqual(g.B.shape, (3, 3))
        self.assertTrue(np.allclose(np.diag(g.B), 0.0))
        self.assertTrue(np.all((g.B >= 0.0) & (g.B < 1.0)))
        # Directed asymmetry: transmission leader(0) -> follower(1) > follower(1) -> leader(0)
        self.assertGreater(g.B[1, 0], g.B[0, 1])
        # Non-negativity of v_in = L_in^{-1} 1
        self.assertTrue(np.all(g.v_in > 0.0))
        self.assertGreaterEqual(g.q_mean, 0.0)
        self.assertLess(g.q_mean, 1.0)

    def test_03_r1_phase_brake_exact_boundary(self) -> None:
        alloc = AnankeAllocator(["BTC", "ETH"], config=AnankeConfig.canonical_r1())
        self.assertAlmostEqual(alloc._compute_r_tot(0.40), 1.0)
        self.assertAlmostEqual(alloc._compute_r_tot(0.50), 1.0)
        self.assertAlmostEqual(alloc._compute_r_tot(0.575), 0.75)
        self.assertAlmostEqual(alloc._compute_r_tot(0.65), 0.50)
        self.assertAlmostEqual(alloc._compute_r_tot(0.95), 0.50)

    def test_04_strict_zero_lookahead_causality(self) -> None:
        panel = _make_synthetic_panel(n_bars=320, n_assets=4, seed=11)
        syms = list(panel.keys())
        cfg = AnankeConfig.canonical_r1()

        bf_full = AnankeAllocator(syms, cfg).budget_frame(panel)

        # Mutate all future bars strictly after t_cut = 240
        t_cut = 240
        panel_mut = {s: df.copy() for s, df in panel.items()}
        for s in syms:
            panel_mut[s].iloc[t_cut + 1 :, :] *= 3.7
        bf_mut = AnankeAllocator(syms, cfg).budget_frame(panel_mut)

        np.testing.assert_allclose(
            bf_full["q_mean"].iloc[: t_cut + 1].to_numpy(),
            bf_mut["q_mean"].iloc[: t_cut + 1].to_numpy(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            bf_full["r_tot"].iloc[: t_cut + 1].to_numpy(),
            bf_mut["r_tot"].iloc[: t_cut + 1].to_numpy(),
            atol=1e-12,
        )

    def test_05_streaming_equals_batch_exact_parity(self) -> None:
        panel = _make_synthetic_panel(n_bars=300, n_assets=4, seed=21)
        syms = list(panel.keys())
        cfg = AnankeConfig.canonical_r1()

        bf = AnankeAllocator(syms, cfg).budget_frame(panel)

        stream_alloc = AnankeAllocator(syms, cfg)
        idx = panel[syms[0]].index
        stream_q, stream_r = [], []
        for t, ts in enumerate(idx):
            closes = {s: float(panel[s]["close"].iloc[t]) for s in syms}
            b = stream_alloc.on_macro_bar(ts, closes)
            stream_q.append(b.q_mean)
            stream_r.append(b.r_tot)

        np.testing.assert_allclose(stream_q, bf["q_mean"].to_numpy(), atol=1e-12)
        np.testing.assert_allclose(stream_r, bf["r_tot"].to_numpy(), atol=1e-12)

    def test_06_checkpoint_restore_bit_for_bit_determinism(self) -> None:
        panel = _make_synthetic_panel(n_bars=300, n_assets=3, seed=33)
        syms = list(panel.keys())
        idx = panel[syms[0]].index
        cfg = AnankeConfig.r1_with_heat_cap(4.0)

        a_full = AnankeAllocator(syms, cfg)
        a_split = AnankeAllocator(syms, cfg)

        for t in range(210):
            closes = {s: float(panel[s]["close"].iloc[t]) for s in syms}
            a_full.on_macro_bar(idx[t], closes)
            a_split.on_macro_bar(idx[t], closes)

        a_full.on_position_opened(syms[0], +1, 0.25)
        a_split.on_position_opened(syms[0], +1, 0.25)

        blob = json.dumps(a_split.checkpoint())
        a_resumed = AnankeAllocator(syms, cfg)
        a_resumed.restore(json.loads(blob))

        for t in range(210, 300):
            closes = {s: float(panel[s]["close"].iloc[t]) for s in syms}
            b1 = a_full.on_macro_bar(idx[t], closes)
            b2 = a_resumed.on_macro_bar(idx[t], closes)
            self.assertEqual(b1.q_mean, b2.q_mean)
            self.assertEqual(b1.r_tot, b2.r_tot)

        d1 = a_full.evaluate_entry(idx[-1], syms[1], +1)
        d2 = a_resumed.evaluate_entry(idx[-1], syms[1], +1)
        self.assertEqual(d1, d2)

    def test_07_optional_eq1_heat_gate_and_anti_coordination(self) -> None:
        syms = ["BTC", "ETH", "SOL"]
        cfg = AnankeConfig.r1_with_heat_cap(heat_cap=2.0)
        alloc = AnankeAllocator(syms, cfg)
        # Inject strong coupling B = 0.8 off-diagonal
        alloc._B = np.array([[0.0, 0.8, 0.8], [0.8, 0.0, 0.8], [0.8, 0.8, 0.0]])

        # Open 2 same-side LONG positions with locked weight 0.30 each
        alloc.on_position_opened("BTC", +1, 0.30)
        alloc.on_position_opened("ETH", +1, 0.30)

        # Third same-side LONG on SOL: phi_SOL = 0.8*(0.3*3) + 0.8*(0.3*3) = 1.44 -> exp(1.44)=4.22 > 2.0 -> REJECT
        dec_same = alloc.evaluate_entry("2025-06-01", "SOL", +1)
        self.assertFalse(dec_same.admitted)
        self.assertEqual(dec_same.reason, "REJECT_CLUSTER_HEAT")
        self.assertGreater(dec_same.cluster_heat_lhs, 2.0)

        # Opposite-side SHORT on SOL (anti-coordination): phi_SOL = 0.0 -> exp(0)=1.0 <= 2.0 -> ADMIT
        dec_opp = alloc.evaluate_entry("2025-06-01", "SOL", -1)
        self.assertTrue(dec_opp.admitted)
        self.assertAlmostEqual(dec_opp.cluster_heat_lhs, 1.0)

        # Closing ETH via TradeReceipt reduces heat cleanly
        alloc.on_trade_receipt(TradeReceipt("2025-06-02", "ETH", +1, 100.0, 110.0, 0.30, 0.02))
        self.assertNotIn("ETH", alloc.active_positions)

    def test_08_coupled_backtest_smoke(self) -> None:
        panel = _make_synthetic_panel(n_bars=450, n_assets=3, seed=99)
        alloc = AnankeAllocator(list(panel.keys()), config=AnankeConfig.canonical_r1())
        res = alloc.backtest_elegos(panel, already_macro=True, next_bar_open=True)
        self.assertIn("sharpe", res.metrics)
        self.assertIn("calmar", res.metrics)
        self.assertTrue(math.isfinite(res.metrics["max_dd_pct"]))
        self.assertTrue((res.r_tot_series >= 0.50 - 1e-12).all())
        self.assertTrue((res.r_tot_series <= 1.00 + 1e-12).all())


if __name__ == "__main__":
    unittest.main()
