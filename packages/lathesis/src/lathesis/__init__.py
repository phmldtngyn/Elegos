"""Lathesis — Canonical Entry Engine for Project elegos."""
from lathesis.config import LathesisConfig
from lathesis.contracts import EntrySignal, LathesisBacktestResult
from lathesis.features import compute_causal_features, resample_ohlcv
from lathesis.model import LathesisModel

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "LathesisConfig",
    "EntrySignal",
    "LathesisBacktestResult",
    "LathesisModel",
    "resample_ohlcv",
    "compute_causal_features",
]
