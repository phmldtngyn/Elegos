"""Althea — Unified Production Exit, Regime-Monitoring & Volatility-Targeting Model."""
from althea.backtest import (
    BacktestResult,
    calibrate_cusum,
    compute_metrics,
    load_ohlcv_csv,
    ma_crossover_signals,
    run_backtest,
)
from althea.calibration import CalibrationReport, calibrate_dynamics
from althea.config import ERIConfig, RegimeParams, build_regime_params
from althea.engine import ERIEngine, StepOutput, TradeState
from althea.estimators import HamiltonFilter, PageCUSUMMonitor, RSEWMAEstimator, RegimeUKF, rogers_satchell
from althea.model import AltheaBacktestResult, AltheaConfig, AltheaDecision, AltheaModel, resample_ohlcv
from althea.solver import TrainedPolicy, train_rbsde_coefficients

__version__ = "1.0.2"

__all__ = [
    "AltheaModel",
    "AltheaConfig",
    "AltheaDecision",
    "AltheaBacktestResult",
    "resample_ohlcv",
    "ERIConfig",
    "ERIEngine",
    "TradeState",
    "StepOutput",
    "RegimeParams",
    "build_regime_params",
    "HamiltonFilter",
    "PageCUSUMMonitor",
    "RSEWMAEstimator",
    "RegimeUKF",
    "rogers_satchell",
    "CalibrationReport",
    "calibrate_dynamics",
    "calibrate_cusum",
    "compute_metrics",
    "load_ohlcv_csv",
    "ma_crossover_signals",
    "run_backtest",
    "BacktestResult",
    "TrainedPolicy",
    "train_rbsde_coefficients",
]
