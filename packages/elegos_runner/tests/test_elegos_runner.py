"""Unit & integration tests for elegos-runner v1.0.0."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from elegos_runner import BinanceVisionFeed, ElegosOrchestrator, OHLCVBar, RunnerConfig


def _synth_panel(n_bars: int = 420, syms: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT"), seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n_bars, freq="4h", tz="UTC")
    factor = rng.normal(0.0004, 0.012, size=n_bars)
    panel: dict[str, pd.DataFrame] = {}
    for j, s in enumerate(syms):
        lr = (0.9 + 0.35 * j) * factor + rng.normal(0.0, 0.008, size=n_bars)
        c = 100.0 * np.exp(np.cumsum(lr))
        o = np.r_[100.0, c[:-1]]
        h = np.maximum(o, c) * (1.0 + rng.uniform(0.001, 0.01, size=n_bars))
        l = np.minimum(o, c) * (1.0 - rng.uniform(0.001, 0.01, size=n_bars))
        panel[s] = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1000.0}, index=idx)
    return panel


class TestElegosRunner(unittest.TestCase):
    def test_01_config_validation(self) -> None:
        c = RunnerConfig()
        self.assertEqual(len(c.symbols), 8)
        self.assertEqual(c.ananke_preset, "canonical_r1")
        with self.assertRaises(ValueError):
            RunnerConfig(symbols=("BTCUSDT", "BTCUSDT"))
        with self.assertRaises(ValueError):
            RunnerConfig(warmup_bars=50)

    def test_02_closed_candle_filter_drops_in_progress_bar(self) -> None:
        now_ms = 1_700_014_400_000
        raw = [
            [now_ms - 28_800_000, "100", "105", "99", "104", "50", now_ms - 14_400_001, "0", 10, "0", "0", "0"],
            [now_ms - 14_400_000, "104", "106", "103", "105", "60", now_ms - 1, "0", 10, "0", "0", "0"],
            # In-progress bar (close_time > now_ms): MUST be dropped
            [now_ms, "105", "109", "105", "108", "12", now_ms + 14_399_999, "0", 3, "0", "0", "0"],
        ]
        df = BinanceVisionFeed.filter_closed_klines(raw, now_ms=now_ms)
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(float(df["close"].iloc[-1]), 105.0)

    def test_03_idempotent_duplicate_bar_is_noop(self) -> None:
        panel = _synth_panel(n_bars=260)
        cfg = RunnerConfig(symbols=tuple(panel.keys()))
        orch = ElegosOrchestrator(cfg)
        orch.warmup_from_panel(panel)
        reps = orch.step_dataframe(panel)
        self.assertEqual(len(reps), 20)
        eq_before = orch.equity

        # Re-submitting the exact same last bar must be skipped without mutating equity
        last_ts = panel[cfg.symbols[0]].index[-1]
        bars = {
            s: OHLCVBar(last_ts, 100.0, 101.0, 99.0, 100.5, 10.0)
            for s in cfg.symbols
        }
        rep_dup = orch.step_bar(last_ts, bars)
        self.assertEqual(rep_dup.status, "SKIPPED_ALREADY_PROCESSED")
        self.assertEqual(orch.equity, eq_before)

    def test_04_atomic_json_checkpoint_bit_for_bit_parity(self) -> None:
        panel = _synth_panel(n_bars=400, seed=19)
        cfg = RunnerConfig(symbols=tuple(panel.keys()))

        # Uninterrupted run
        o_full = ElegosOrchestrator(cfg)
        o_full.warmup_from_panel(panel)
        r_full = [rep.bar_return for rep in o_full.step_dataframe(panel)]

        # Interrupted run with atomic JSON save/load at bar 320
        o_part = ElegosOrchestrator(cfg)
        o_part.warmup_from_panel(panel)
        p1 = {s: df.iloc[:320] for s, df in panel.items()}
        r1 = [rep.bar_return for rep in o_part.step_dataframe(p1)]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "state.json"
            o_part.save_checkpoint(ckpt)
            o_resumed = ElegosOrchestrator.load_checkpoint(ckpt)
            r2 = [rep.bar_return for rep in o_resumed.step_dataframe(panel)]

            # Also verify ledger flushing
            o_resumed.flush_ledgers(td, o_part.step_dataframe(p1))
            self.assertTrue(ckpt.exists())

        np.testing.assert_allclose(r_full, r1 + r2, atol=1e-12)
        self.assertAlmostEqual(o_full.equity, o_resumed.equity, places=10)

    def test_05_ledger_csv_persistence(self) -> None:
        panel = _synth_panel(n_bars=320, seed=7)
        cfg = RunnerConfig(symbols=tuple(panel.keys()))
        orch = ElegosOrchestrator(cfg)
        orch.warmup_from_panel(panel)
        reports = orch.step_dataframe(panel)
        with tempfile.TemporaryDirectory() as td:
            orch.flush_ledgers(td, reports)
            eq_df = pd.read_csv(Path(td) / "equity.csv")
            self.assertEqual(len(eq_df), len(reports))
            self.assertIn("q_mean", eq_df.columns)
            self.assertIn("r_tot", eq_df.columns)


if __name__ == "__main__":
    unittest.main()
