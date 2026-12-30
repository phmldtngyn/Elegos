"""ElegosOrchestrator — Production 3-Pillar Event-Contract Paper/Live Trading Engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from althea import AltheaConfig, AltheaModel
from ananke import AnankeAllocator, AnankeConfig, TradeReceipt
from lathesis import LathesisConfig, LathesisModel

from elegos_runner.config import RunnerConfig
from elegos_runner.feed import OHLCVBar


@dataclass(frozen=True)
class StepReport:
    """Summary emitted after processing one closed 4h bar across the full universe."""

    timestamp: str
    status: str                  # "PROCESSED" or "SKIPPED_ALREADY_PROCESSED"
    bar_return: float
    equity: float
    gross_exposure: float
    q_mean: float
    r_tot: float
    in_r1_regime: bool
    entries: tuple[str, ...]
    exits: tuple[str, ...]
    vetoes: tuple[str, ...]
    rejections: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ElegosOrchestrator:
    """Wires LathesisModel (v1.0) + AltheaModel (v1.0.1) + AnankeAllocator (v1.0) via Event Contracts."""

    def __init__(self, config: RunnerConfig | None = None) -> None:
        self.cfg = config or RunnerConfig()
        self.symbols = self.cfg.symbols

        self._lat_cfg = LathesisConfig.macro_wave(recommended_althea_k=self.cfg.althea_k_trail)
        self._alt_cfg = AltheaConfig.macro_wave(
            k_trail=self.cfg.althea_k_trail,
            emergency_mult=self.cfg.althea_emergency_mult,
            target_vol=self.cfg.althea_target_vol,
            w_min=self.cfg.althea_w_min,
            cost_bps=self.cfg.cost_bps,
        )
        self._ana_cfg = self._build_ananke_config()

        self.lathesis: dict[str, LathesisModel] = {s: LathesisModel(self._lat_cfg, symbol=s) for s in self.symbols}
        self.althea: dict[str, AltheaModel] = {s: AltheaModel(self._alt_cfg) for s in self.symbols}
        self.ananke = AnankeAllocator(self.symbols, config=self._ana_cfg)

        # Portfolio ledger state
        self._warmed_up: bool = False
        self.last_processed_ts: pd.Timestamp | None = None
        self.equity: float = float(self.cfg.initial_equity)
        self.peak_equity: float = float(self.cfg.initial_equity)
        self.locked_weights: dict[str, float] = {s: 0.0 for s in self.symbols}
        self.entry_prices: dict[str, float] = {s: 0.0 for s in self.symbols}
        self.prev_closes: dict[str, float] = {s: 0.0 for s in self.symbols}
        self.total_trades: int = 0
        self.closed_trades_buffer: list[dict[str, Any]] = []

    def _build_ananke_config(self) -> AnankeConfig:
        if self.cfg.ananke_preset == "canonical_r1":
            cfg = AnankeConfig.canonical_r1()
        elif self.cfg.ananke_preset == "r1_with_heat_cap":
            cap = 4.0 if self.cfg.ananke_heat_cap is None else self.cfg.ananke_heat_cap
            cfg = AnankeConfig.r1_with_heat_cap(heat_cap=cap)
        else:
            cfg = AnankeConfig.equal_weight()
        if self.cfg.ananke_heat_cap is not None and self.cfg.ananke_preset != "r1_with_heat_cap":
            d = cfg.to_dict()
            d["heat_cap"] = self.cfg.ananke_heat_cap
            cfg = AnankeConfig(**d)
        return cfg

    def warmup_from_panel(self, panel_4h: Mapping[str, pd.DataFrame]) -> pd.Timestamp:
        """Strictly causal cold-start warmup of all 3 pillars on aligned 4h OHLCV history."""
        idx = panel_4h[self.symbols[0]].index
        if len(idx) < self.cfg.warmup_bars:
            raise ValueError(f"Need at least {self.cfg.warmup_bars} aligned 4h bars for warmup; got {len(idx)}")

        df_slice = {s: panel_4h[s].iloc[: self.cfg.warmup_bars] for s in self.symbols}
        for s in self.symbols:
            self.althea[s].fit(df_slice[s])
            self.lathesis[s].warmup(df_slice[s])
            self.prev_closes[s] = float(df_slice[s]["close"].iloc[-1])

        self.ananke.reset()
        w_idx = df_slice[self.symbols[0]].index
        for t in range(len(w_idx)):
            ts = w_idx[t]
            self.ananke.on_macro_bar(ts, {s: float(df_slice[s]["close"].iloc[t]) for s in self.symbols})

        self.last_processed_ts = pd.Timestamp(w_idx[-1])
        self._warmed_up = True
        return self.last_processed_ts

    def step_bar(self, timestamp: Any, bars: Mapping[str, OHLCVBar]) -> StepReport:
        """Advance all 3 pillars by one closed 4h bar (strictly causal & idempotent)."""
        if not self._warmed_up:
            raise RuntimeError("Call warmup_from_panel() or load_checkpoint() before step_bar().")

        ts = pd.Timestamp(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        if self.last_processed_ts is not None and ts <= self.last_processed_ts:
            return StepReport(
                timestamp=ts.isoformat(),
                status="SKIPPED_ALREADY_PROCESSED",
                bar_return=0.0,
                equity=self.equity,
                gross_exposure=sum(self.locked_weights.values()),
                q_mean=self.ananke._q_mean,
                r_tot=self.ananke._r_tot,
                in_r1_regime=bool(self.ananke._q_mean > self._ana_cfg.q_thresh),
                entries=(),
                exits=(),
                vetoes=(),
                rejections=(),
            )

        c0 = self.cfg.cost_bps * 1e-4
        closes_map = {s: float(bars[s].close) for s in self.symbols}
        budget = self.ananke.on_macro_bar(ts, closes_map)

        bar_r = 0.0
        entries: list[str] = []
        exits: list[str] = []
        vetoes: list[str] = []
        rejections: list[str] = []

        for s in self.symbols:
            b = bars[s]
            o, h, l, c, v = float(b.open), float(b.high), float(b.low), float(b.close), float(b.volume)
            lr = math.log(max(c, 1e-12) / max(self.prev_closes[s], 1e-12))

            was_open = self.althea[s].q != 0
            open_dir = self.althea[s].q
            open_w = self.locked_weights[s]
            if was_open:
                bar_r += open_w * open_dir * lr

            # Pillar 1: Lathesis EntrySignal
            esig = self.lathesis[s].on_macro_bar(ts, o, h, l, c, v)
            admitted_side = 0
            adm_budget = 0.0
            if (not was_open) and esig.is_actionable:
                # Pillar 3: Ananke AdmissionDecision
                adm = self.ananke.evaluate_entry(ts, s, esig.side)
                if adm.admitted:
                    admitted_side = esig.side
                    adm_budget = adm.budget_cap
                else:
                    rejections.append(f"{s}:{adm.reason}")

            # Pillar 2: Althea Exit / Entry-VT / Dir-CUSUM (with entry-locked sigma_macro handover)
            dec = self.althea[s].on_macro_bar(
                o, h, l, c,
                volume=v,
                entry_signal=admitted_side,
                entry_sigma_macro=esig.sigma_macro if admitted_side != 0 else None,
            )

            if dec.action == "EXIT":
                if dec.reason == "macro_emergency" and self.entry_prices[s] > 0.0:
                    prev_pi = open_dir * math.log(max(self.prev_closes[s], 1e-12) / max(self.entry_prices[s], 1e-12))
                    bar_r += open_w * ((dec.unrealized_log_ret - prev_pi) - open_dir * lr)
                bar_r -= open_w * c0
                self.total_trades += 1
                net_lr = open_w * (dec.unrealized_log_ret - c0)
                receipt = TradeReceipt(
                    timestamp=ts, symbol=s, side=open_dir,
                    entry_price=self.entry_prices[s], exit_price=c,
                    locked_weight=open_w, net_log_return=net_lr, reason=dec.reason,
                )
                self.ananke.on_trade_receipt(receipt)
                self.closed_trades_buffer.append({
                    "timestamp": ts.isoformat(),
                    "symbol": s,
                    "side": open_dir,
                    "entry_price": self.entry_prices[s],
                    "exit_price": c,
                    "locked_weight": open_w,
                    "net_log_return": net_lr,
                    "reason": dec.reason,
                })
                exits.append(f"{s}:{dec.reason}")
                self.locked_weights[s] = 0.0
                self.entry_prices[s] = 0.0
            elif dec.action in ("ENTER_LONG", "ENTER_SHORT"):
                w_final = adm_budget * dec.weight
                self.locked_weights[s] = w_final
                self.entry_prices[s] = c
                self.ananke.on_position_opened(s, dec.direction, w_final)
                entries.append(f"{s}:{'LONG' if dec.direction > 0 else 'SHORT'}({w_final:.3f})")
            elif dec.action == "VETO":
                vetoes.append(f"{s}:{dec.reason}")

            self.prev_closes[s] = c

        self.equity *= math.exp(bar_r)
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        self.last_processed_ts = ts

        return StepReport(
            timestamp=ts.isoformat(),
            status="PROCESSED",
            bar_return=bar_r,
            equity=self.equity,
            gross_exposure=sum(self.locked_weights.values()),
            q_mean=budget.q_mean,
            r_tot=budget.r_tot,
            in_r1_regime=budget.in_r1_regime,
            entries=tuple(entries),
            exits=tuple(exits),
            vetoes=tuple(vetoes),
            rejections=tuple(rejections),
        )

    def step_dataframe(self, panel_4h: Mapping[str, pd.DataFrame]) -> list[StepReport]:
        """Process all bars strictly newer than `last_processed_ts` in chronological order."""
        idx = panel_4h[self.symbols[0]].index
        reports: list[StepReport] = []
        for ts in idx:
            ts_utc = pd.Timestamp(ts)
            if ts_utc.tzinfo is None:
                ts_utc = ts_utc.tz_localize("UTC")
            if self.last_processed_ts is not None and ts_utc <= self.last_processed_ts:
                continue
            bars = {
                s: OHLCVBar(
                    timestamp=ts_utc,
                    open=float(panel_4h[s].loc[ts, "open"]),
                    high=float(panel_4h[s].loc[ts, "high"]),
                    low=float(panel_4h[s].loc[ts, "low"]),
                    close=float(panel_4h[s].loc[ts, "close"]),
                    volume=float(panel_4h[s].loc[ts, "volume"]),
                )
                for s in self.symbols
            }
            reports.append(self.step_bar(ts_utc, bars))
        return reports

    def checkpoint(self) -> dict[str, Any]:
        """Serialize complete 3-pillar orchestrator state to a JSON-compatible dict."""
        return {
            "schema_version": "1.0.0",
            "config": self.cfg.to_dict(),
            "warmed_up": self._warmed_up,
            "last_processed_ts": None if self.last_processed_ts is None else self.last_processed_ts.isoformat(),
            "equity": self.equity,
            "peak_equity": self.peak_equity,
            "locked_weights": dict(self.locked_weights),
            "entry_prices": dict(self.entry_prices),
            "prev_closes": dict(self.prev_closes),
            "total_trades": self.total_trades,
            "lathesis": {s: self.lathesis[s].checkpoint() for s in self.symbols},
            "althea": {s: self.althea[s].checkpoint() for s in self.symbols},
            "ananke": self.ananke.checkpoint(),
        }

    @classmethod
    def from_checkpoint(cls, state: dict[str, Any]) -> "ElegosOrchestrator":
        """Reconstruct a bit-for-bit identical ElegosOrchestrator from a checkpoint dict."""
        cfg = RunnerConfig.from_dict(state["config"])
        orch = cls(config=cfg)
        orch._warmed_up = bool(state["warmed_up"])
        ts_raw = state["last_processed_ts"]
        orch.last_processed_ts = None if ts_raw is None else pd.Timestamp(ts_raw)
        orch.equity = float(state["equity"])
        orch.peak_equity = float(state["peak_equity"])
        orch.locked_weights = {s: float(state["locked_weights"][s]) for s in orch.symbols}
        orch.entry_prices = {s: float(state["entry_prices"][s]) for s in orch.symbols}
        orch.prev_closes = {s: float(state["prev_closes"][s]) for s in orch.symbols}
        orch.total_trades = int(state["total_trades"])
        for s in orch.symbols:
            orch.lathesis[s].restore(state["lathesis"][s])
            orch.althea[s].restore(state["althea"][s])
        orch.ananke.restore(state["ananke"])
        return orch

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically persist checkpoint JSON via temp-file + os.replace."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.checkpoint(), indent=2), encoding="utf-8")
        os.replace(tmp, target)
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "ElegosOrchestrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_checkpoint(data)

    def flush_ledgers(self, state_dir: str | Path, reports: list[StepReport]) -> None:
        """Append new StepReports to equity.csv and closed trades to trades.csv."""
        sdir = Path(state_dir)
        sdir.mkdir(parents=True, exist_ok=True)

        if reports:
            eq_path = sdir / "equity.csv"
            write_hdr = not eq_path.exists()
            with eq_path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["timestamp", "bar_return", "equity", "gross_exposure", "q_mean", "r_tot", "in_r1_regime"],
                )
                if write_hdr:
                    w.writeheader()
                for rep in reports:
                    if rep.status == "PROCESSED":
                        w.writerow({
                            "timestamp": rep.timestamp,
                            "bar_return": f"{rep.bar_return:.8f}",
                            "equity": f"{rep.equity:.4f}",
                            "gross_exposure": f"{rep.gross_exposure:.6f}",
                            "q_mean": f"{rep.q_mean:.6f}",
                            "r_tot": f"{rep.r_tot:.6f}",
                            "in_r1_regime": rep.in_r1_regime,
                        })

        if self.closed_trades_buffer:
            tr_path = sdir / "trades.csv"
            write_hdr = not tr_path.exists()
            with tr_path.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["timestamp", "symbol", "side", "entry_price", "exit_price", "locked_weight", "net_log_return", "reason"],
                )
                if write_hdr:
                    w.writeheader()
                for row in self.closed_trades_buffer:
                    w.writerow(row)
            self.closed_trades_buffer.clear()
