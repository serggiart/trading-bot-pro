"""Deterministic tests for AnomalyBacktestEngine (shock-reversal vs falling-knife)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest import AnomalyBacktestConfig, AnomalyBacktestEngine


def _make_shock_reversal_df() -> pd.DataFrame:
    """Build a synthetic 120-bar daily series with an explicit -10% gap/volume shock and rebound."""
    dates = pd.bdate_range("2023-01-03", periods=120)
    rng = np.random.default_rng(42)
    closes = np.empty(120, dtype=np.float64)
    closes[0] = 100.0
    for i in range(1, 75):
        closes[i] = closes[i - 1] * (1.0 + rng.normal(0.0005, 0.008))

    opens = closes * 0.999
    highs = closes * 1.008
    lows = closes * 0.992
    vols = np.full(120, 1_000_000.0)

    # Bar 75: Severe shock (-10% gap down, z << -3, RVOL = 4.0x)
    pre = closes[74]
    opens[75] = pre * 0.91
    highs[75] = pre * 0.92
    lows[75] = pre * 0.885
    closes[75] = pre * 0.895
    vols[75] = 4_000_000.0

    # Bar 76: Continuation dip (day 1) still weak so day-1 isn't entered
    opens[76] = closes[75] * 0.998
    highs[76] = closes[75] * 1.002
    lows[76] = lows[75] * 1.001
    closes[76] = closes[75] * 0.996
    vols[76] = 2_000_000.0

    # Bar 77 (day 2): Strong stabilization reversal green candle (IBS > 0.70, RSI turning up, floor held)
    opens[77] = closes[76] * 1.002
    lows[77] = lows[75] * 1.005
    closes[77] = closes[76] * 1.025
    highs[77] = closes[77] * 1.005
    vols[77] = 1_800_000.0

    # Bars 78-95: Mean-reversion rebound back above pre-shock close
    for i in range(78, 120):
        step = 1.012 if i <= 92 else 1.001
        closes[i] = closes[i - 1] * step
        opens[i] = closes[i - 1]
        highs[i] = closes[i] * 1.01
        lows[i] = min(opens[i], closes[i]) * 0.995
        vols[i] = 1_100_000.0

    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=dates,
    )


def test_anomaly_backtest_detects_shock_and_executes_guardian_reversal() -> None:
    df = _make_shock_reversal_df()
    cfg = AnomalyBacktestConfig(
        initial_capital=500.0,
        slippage_pct=0.001,
        shock_max_hold_bars=25,
        allow_fractional_shares=True,
    )
    report = AnomalyBacktestEngine(config=cfg).run({"NVDA": df})

    assert len(report.detected_shocks) >= 1
    assert report.detected_shocks[0].symbol == "NVDA"
    assert report.detected_shocks[0].z_score <= -3.0
    assert report.detected_shocks[0].rvol >= 2.5

    assert report.shock_reversal.full_metrics.total_trades >= 1
    assert report.shock_reversal.full_metrics.total_return_pct > 0.0
    assert any(
        t.exit_reason in {"SHOCK_PARTIAL_EXIT", "SHOCK_TARGET_EXIT", "SHOCK_GAP_FILL"}
        for t in report.shock_reversal.trades
    )
    assert report.falling_knife.full_metrics.total_trades >= 1
