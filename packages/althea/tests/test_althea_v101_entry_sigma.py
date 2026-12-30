"""Tests for Althea v1.0.1 entry-locked entry_sigma_macro handover and macro_wave preset."""
from __future__ import annotations

import json
import unittest
import numpy as np
import pandas as pd

from althea import AltheaConfig, AltheaModel


class TestAltheaV101EntrySigma(unittest.TestCase):
    def _warmup_df(self, n: int = 120) -> pd.DataFrame:
        rng = np.random.default_rng(7)
        idx = pd.date_range("2021-01-01", periods=n, freq="4h", tz="UTC")
        lr = rng.normal(0.0, 0.03, size=n)  # High warmup vol ~3% per 4h
        c = 100.0 * np.exp(np.cumsum(lr))
        o = np.r_[100.0, c[:-1]]
        h = np.maximum(o, c) * 1.01
        l = np.minimum(o, c) * 0.99
        return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1000.0}, index=idx)

    def test_entry_sigma_macro_overrides_stale_fit_sigma(self) -> None:
        df = self._warmup_df()
        m = AltheaModel(AltheaConfig.macro_wave(k_trail=6.0))
        m.fit(df)
        self.assertGreater(m.sigma_macro, 0.02)

        # Enter LONG with a low rolling entry_sigma_macro = 0.005 (6 * 0.005 = 3% trail)
        last_c = float(df["close"].iloc[-1])
        dec = m.on_macro_bar(last_c, last_c * 1.005, last_c * 0.998, last_c * 1.002, volume=1000.0,
                             entry_signal=1, entry_sigma_macro=0.005)
        if dec.action == "VETO":
            # Disable dir_cusum halt if warmup triggered it
            m.engine.cusum.s_stat = 0.0
            m.engine.cusum.halt_h = 1e9
            dec = m.on_macro_bar(last_c, last_c * 1.005, last_c * 0.998, last_c * 1.002, volume=1000.0,
                                 entry_signal=1, entry_sigma_macro=0.005)
        self.assertEqual(dec.action, "ENTER_LONG")
        self.assertAlmostEqual(m.trade_sigma, 0.005)

        # Checkpoint & restore preserves trade_sigma and entry_px
        snap = json.loads(json.dumps(m.checkpoint()))
        m2 = AltheaModel(AltheaConfig.macro_wave(k_trail=6.0))
        m2.fit(df)
        m2.restore(snap)
        self.assertAlmostEqual(m2.trade_sigma, 0.005)
        self.assertAlmostEqual(m2.entry_px, m.entry_px)

        # A 3.5% drop should exit under locked 0.005 sigma (6*0.005=3%), whereas stale 0.03 sigma would hold (18%)
        drop_c = m2.entry_px * np.exp(-0.035)
        dec2 = m2.on_macro_bar(m2.entry_px, m2.entry_px, drop_c, drop_c, volume=1000.0)
        self.assertEqual(dec2.action, "EXIT")
        self.assertEqual(dec2.reason, "macro_trail")


if __name__ == "__main__":
    unittest.main()
