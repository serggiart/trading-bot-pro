"""Deterministic historical backtest engine and local Parquet candle cache."""

from src.backtest.anomaly_backtest import (
    AnomalyBacktestConfig,
    AnomalyBacktestEngine,
    AnomalyBacktestReport,
    AnomalyRunSummary,
    ShockEventRecord,
)
from src.backtest.engine import (
    BacktestEngine,
    calculate_ema_series,
    calculate_rsi_series,
    compute_backtest_metrics,
)
from src.backtest.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestReport,
    SimulatedTrade,
)
from src.backtest.parquet_store import ParquetCandleStore

__all__ = [
    "AnomalyBacktestConfig",
    "AnomalyBacktestEngine",
    "AnomalyBacktestReport",
    "AnomalyRunSummary",
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestReport",
    "ParquetCandleStore",
    "ShockEventRecord",
    "SimulatedTrade",
    "calculate_ema_series",
    "calculate_rsi_series",
    "compute_backtest_metrics",
]
