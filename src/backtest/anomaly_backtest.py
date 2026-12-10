"""Long-horizon (5-10y) historical anomaly/shock-reversal backtester gated by RiskGuardian."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.engine import (
    _extract_ohlcv_column,
    _format_bar_date,
    _normalize_timestamp_index,
    _to_ny_datetime,
    calculate_ema_series,
    calculate_rsi_series,
    compute_backtest_metrics,
)
from src.backtest.models import BacktestMetrics, SimulatedTrade
from src.guardian import (
    GuardianConfig,
    MarketContext,
    PortfolioPosition,
    RiskGuardian,
    ShockContext,
    TradeCandidate,
)
from src.universe.market_data import calculate_atr, calculate_avg_volume


@dataclass(frozen=True, slots=True)
class AnomalyBacktestConfig:
    """Configuration for 5-10y historical shock-reversal backtesting."""

    initial_capital: float = 500.0
    slippage_pct: float = 0.001
    shock_z_threshold: float = -3.0
    shock_rvol_min: float = 2.5
    shock_gap_max: float = -0.02
    shock_dedup_bars: int = 10
    shock_max_hold_bars: int = 25
    partial_take_profit_pct: float = 0.50
    runner_trailing_atr_mult: float = 1.5
    default_vix: float = 18.0
    allow_fractional_shares: bool = True
    is_cutoff_date: str = "2021-12-31"
    cache_dir: Path = Path("/tmp/trading_bot_anomaly_candles")


@dataclass(frozen=True, slots=True)
class ShockEventRecord:
    """Detected historical price-volume shock proxy event."""

    symbol: str
    shock_date: str
    z_score: float
    rvol: float
    gap_pct: float
    shock_low: float
    pre_shock_close: float
    rsi_at_shock: float


@dataclass(frozen=True, slots=True)
class AnomalyRunSummary:
    """Summary metrics for a single shock strategy run (full, IS, OOS)."""

    name: str
    full_metrics: BacktestMetrics
    is_metrics: BacktestMetrics
    oos_metrics: BacktestMetrics
    stop_loss_rate: float
    trades: list[SimulatedTrade] = field(default_factory=list)
    vetoed_entries_count: int = 0


@dataclass(frozen=True, slots=True)
class AnomalyBacktestReport:
    """Comparative report: Guardian Shock-Reversal vs Falling Knife (t=0) baseline."""

    detected_shocks: list[ShockEventRecord]
    shock_reversal: AnomalyRunSummary
    falling_knife: AnomalyRunSummary


@dataclass(slots=True)
class _PreparedAnomalySymbol:
    symbol: str
    sector: str
    dates: list[pd.Timestamp]
    date_to_pos: dict[pd.Timestamp, int]
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    ema_series: pd.Series
    rsi_series: pd.Series
    z_scores: np.ndarray
    rvols: np.ndarray
    gaps: np.ndarray
    dd5: np.ndarray


@dataclass(slots=True)
class _ActiveShockEvent:
    symbol: str
    shock_pos: int
    shock_date: str
    z_score: float
    rvol: float
    dd5: float
    shock_low: float
    pre_shock_close: float
    rsi_at_shock: float
    attempted: bool = False


@dataclass(slots=True)
class _OpenShockPosition:
    symbol: str
    sector: str
    entry_date: str
    entry_price: float
    shares: float
    stop_price: float
    stop_distance: float
    pre_shock_close: float
    highest_price: float
    bars_held: int = 0
    partial_done: bool = False


class AnomalyBacktestEngine:
    """Deterministic shock-reversal backtester using real RiskGuardian(trade_mode='shock_reversal')."""

    def __init__(
        self,
        guardian: RiskGuardian | None = None,
        config: AnomalyBacktestConfig | None = None,
    ) -> None:
        self.config = config or AnomalyBacktestConfig()
        self.guardian = guardian or RiskGuardian(
            GuardianConfig(
                max_vix=30.0,
                shock_max_portfolio_exposure_pct=0.20,
                shock_max_asset_exposure_pct=0.125,
                shock_risk_per_trade_pct=0.0075,
                shock_max_stop_loss_pct=0.08,
                shock_max_positions=1,
            )
        )

    def _prepare_symbols(
        self,
        market_data: Mapping[str, pd.DataFrame],
        sector_map: Mapping[str, str] | None,
    ) -> tuple[dict[str, _PreparedAnomalySymbol], list[ShockEventRecord], dict[str, dict[int, _ActiveShockEvent]]]:
        prepared: dict[str, _PreparedAnomalySymbol] = {}
        detected: list[ShockEventRecord] = []
        shocks_by_sym: dict[str, dict[int, _ActiveShockEvent]] = {}

        for raw_sym, raw_df in market_data.items():
            sym = raw_sym.strip().upper()
            if not sym or raw_df is None or raw_df.empty or len(raw_df) < 70:
                continue
            df = raw_df.copy()
            df.index = _normalize_timestamp_index(df.index)
            df = df[~df.index.duplicated(keep="last")].sort_index()

            opens = _extract_ohlcv_column(df, "Open").to_numpy(dtype=np.float64)
            highs = _extract_ohlcv_column(df, "High").to_numpy(dtype=np.float64)
            lows = _extract_ohlcv_column(df, "Low").to_numpy(dtype=np.float64)
            closes_s = _extract_ohlcv_column(df, "Close")
            closes = closes_s.to_numpy(dtype=np.float64)
            volumes = _extract_ohlcv_column(df, "Volume").to_numpy(dtype=np.float64)
            n = len(closes)

            # Strictly causal 60d return z-score, 20d RVOL, overnight gap, and 5d drawdown
            rets = closes_s.pct_change()
            rolling_std = rets.rolling(60, min_periods=30).std(ddof=1).shift(1).to_numpy(dtype=np.float64)
            ret_arr = rets.to_numpy(dtype=np.float64)
            z_scores = np.where(
                np.isfinite(rolling_std) & (rolling_std > 1e-8) & np.isfinite(ret_arr),
                ret_arr / rolling_std,
                0.0,
            )
            gaps = np.zeros(n, dtype=np.float64)
            gaps[1:] = np.where(closes[:-1] > 0.0, (opens[1:] - closes[:-1]) / closes[:-1], 0.0)
            dd5 = np.zeros(n, dtype=np.float64)
            for idx in range(5, n):
                ref = closes[idx - 5]
                dd5[idx] = (closes[idx] - ref) / ref if ref > 0.0 else 0.0

            rvols = np.zeros(n, dtype=np.float64)
            for idx in range(20, n):
                avg_v = calculate_avg_volume(volumes[: idx + 1], period=20, exclude_latest=True)
                rvols[idx] = (volumes[idx] / avg_v) if avg_v > 0.0 else 0.0

            ema_s = calculate_ema_series(closes_s, period=20)
            rsi_s = calculate_rsi_series(closes_s, period=14)
            dates = list(df.index)
            date_to_pos = {ts: i for i, ts in enumerate(dates)}

            sector = (sector_map or {}).get(sym, "Technology")
            prepared[sym] = _PreparedAnomalySymbol(
                symbol=sym,
                sector=sector,
                dates=dates,
                date_to_pos=date_to_pos,
                opens=opens,
                highs=highs,
                lows=lows,
                closes=closes,
                volumes=volumes,
                ema_series=ema_s,
                rsi_series=rsi_s,
                z_scores=z_scores,
                rvols=rvols,
                gaps=gaps,
                dd5=dd5,
            )

            # Detect deduplicated shock events
            sym_shocks: dict[int, _ActiveShockEvent] = {}
            last_shock_pos = -999
            for idx in range(61, n):
                if idx - last_shock_pos < self.config.shock_dedup_bars:
                    continue
                if (
                    z_scores[idx] <= self.config.shock_z_threshold
                    and rvols[idx] >= self.config.shock_rvol_min
                    and gaps[idx] <= self.config.shock_gap_max
                ):
                    rsi_val = float(rsi_s.iloc[idx]) if math.isfinite(float(rsi_s.iloc[idx])) else 50.0
                    pre_close = float(closes[idx - 1])
                    s_date = _format_bar_date(dates[idx])
                    ev = _ActiveShockEvent(
                        symbol=sym,
                        shock_pos=idx,
                        shock_date=s_date,
                        z_score=float(z_scores[idx]),
                        rvol=float(rvols[idx]),
                        dd5=float(dd5[idx]),
                        shock_low=float(lows[idx]),
                        pre_shock_close=pre_close,
                        rsi_at_shock=rsi_val,
                    )
                    sym_shocks[idx] = ev
                    detected.append(
                        ShockEventRecord(
                            symbol=sym,
                            shock_date=s_date,
                            z_score=float(z_scores[idx]),
                            rvol=float(rvols[idx]),
                            gap_pct=float(gaps[idx]),
                            shock_low=float(lows[idx]),
                            pre_shock_close=pre_close,
                            rsi_at_shock=rsi_val,
                        )
                    )
                    last_shock_pos = idx
            shocks_by_sym[sym] = sym_shocks

        return prepared, detected, shocks_by_sym

    def _simulate_mode(
        self,
        *,
        name: str,
        falling_knife: bool,
        prepared: Mapping[str, _PreparedAnomalySymbol],
        shocks_by_sym: Mapping[str, Mapping[int, _ActiveShockEvent]],
        vix_lookup: Mapping[pd.Timestamp, float],
    ) -> AnomalyRunSummary:
        all_dates = sorted({ts for p in prepared.values() for ts in p.dates})
        cash = float(self.config.initial_capital)
        prev_equity = cash
        open_positions: dict[str, _OpenShockPosition] = {}
        active_events: dict[str, _ActiveShockEvent] = {}
        last_known_close: dict[str, float] = {}
        trades: list[SimulatedTrade] = []
        equity_curve: list[tuple[str, float]] = []
        vetoed_count = 0

        for bar_ts in all_dates:
            for sym, p in prepared.items():
                pos_idx = p.date_to_pos.get(bar_ts)
                if pos_idx is not None:
                    last_known_close[sym] = float(p.closes[pos_idx])

            date_str = _format_bar_date(bar_ts)
            bar_dt = _to_ny_datetime(bar_ts)
            bar_vix = vix_lookup.get(bar_ts, self.config.default_vix)

            # 1. Manage open shock positions
            for sym in list(open_positions.keys()):
                pos = open_positions[sym]
                p = prepared[sym]
                pos_idx = p.date_to_pos.get(bar_ts)
                if pos_idx is None:
                    continue

                pos.bars_held += 1
                bar_open = float(p.opens[pos_idx])
                bar_high = float(p.highs[pos_idx])
                bar_low = float(p.lows[pos_idx])
                bar_close = float(p.closes[pos_idx])
                bar_atr = calculate_atr(
                    p.highs[: pos_idx + 1],
                    p.lows[: pos_idx + 1],
                    p.closes[: pos_idx + 1],
                    period=14,
                )
                ema_val = float(p.ema_series.iloc[pos_idx])

                exit_price: float | None = None
                exit_reason: str | None = None

                if bar_low <= pos.stop_price:
                    raw_fill = min(bar_open, pos.stop_price)
                    exit_price = max(0.0, raw_fill * (1.0 - self.config.slippage_pct))
                    exit_reason = "SHOCK_TRAILING_STOP" if pos.partial_done else "SHOCK_STOP_LOSS"
                else:
                    # Target 1: 50% partial take-profit at EMA_20 / pre_shock_close*0.98 or +1.5R
                    t1_candidates = [pos.entry_price + 1.5 * pos.stop_distance]
                    if math.isfinite(ema_val) and ema_val > pos.entry_price:
                        t1_candidates.append(ema_val)
                    if pos.pre_shock_close * 0.98 > pos.entry_price:
                        t1_candidates.append(pos.pre_shock_close * 0.98)
                    target_1 = min(t1_candidates)

                    if not pos.partial_done and bar_high >= target_1:
                        fill_p = max(0.0, target_1 * (1.0 - self.config.slippage_pct))
                        sell_qty = (
                            round(pos.shares * self.config.partial_take_profit_pct, 4)
                            if self.config.allow_fractional_shares
                            else float(math.floor(pos.shares * self.config.partial_take_profit_pct))
                        )
                        rem_qty = round(pos.shares - sell_qty, 4)
                        if (
                            sell_qty > 0.0
                            and rem_qty > 0.0
                            and sell_qty * fill_p >= 10.0
                            and rem_qty * fill_p >= 10.0
                        ):
                            cash += sell_qty * fill_p
                            pnl = (fill_p - pos.entry_price) * sell_qty
                            ret = (fill_p - pos.entry_price) / pos.entry_price
                            trades.append(
                                SimulatedTrade(
                                    symbol=sym,
                                    entry_date=pos.entry_date,
                                    exit_date=date_str,
                                    entry_price=pos.entry_price,
                                    exit_price=fill_p,
                                    shares=sell_qty,
                                    stop_price=pos.stop_price,
                                    take_profit_price=target_1,
                                    pnl=pnl,
                                    return_pct=ret,
                                    exit_reason="SHOCK_PARTIAL_EXIT",
                                )
                            )
                            pos.shares = rem_qty
                            pos.partial_done = True
                            pos.highest_price = max(pos.highest_price, bar_close)
                            pos.stop_price = max(
                                pos.stop_price,
                                round(pos.entry_price * 1.005, 2),
                                round(pos.highest_price - self.config.runner_trailing_atr_mult * bar_atr, 2),
                            )
                        else:
                            exit_price = fill_p
                            exit_reason = "SHOCK_TARGET_EXIT"

                    if exit_price is None:
                        if pos.partial_done and pos.pre_shock_close > pos.entry_price and bar_high >= pos.pre_shock_close:
                            exit_price = max(0.0, pos.pre_shock_close * (1.0 - self.config.slippage_pct))
                            exit_reason = "SHOCK_GAP_FILL"
                        elif pos.bars_held >= self.config.shock_max_hold_bars:
                            exit_price = max(0.0, bar_close * (1.0 - self.config.slippage_pct))
                            exit_reason = "SHOCK_TIME_EXIT"
                        else:
                            pos.highest_price = max(pos.highest_price, bar_close)
                            trail_mult = self.config.runner_trailing_atr_mult if pos.partial_done else 2.0
                            cand_stop = round(pos.highest_price - trail_mult * bar_atr, 2)
                            if pos.partial_done:
                                cand_stop = max(cand_stop, round(pos.entry_price * 1.005, 2))
                            pos.stop_price = max(pos.stop_price, cand_stop)

                if exit_price is not None and exit_reason is not None:
                    cash += pos.shares * exit_price
                    pnl = (exit_price - pos.entry_price) * pos.shares
                    ret = (exit_price - pos.entry_price) / pos.entry_price
                    trades.append(
                        SimulatedTrade(
                            symbol=sym,
                            entry_date=pos.entry_date,
                            exit_date=date_str,
                            entry_price=pos.entry_price,
                            exit_price=exit_price,
                            shares=pos.shares,
                            stop_price=pos.stop_price,
                            take_profit_price=pos.pre_shock_close,
                            pnl=pnl,
                            return_pct=ret,
                            exit_reason=exit_reason,
                        )
                    )
                    del open_positions[sym]

            open_val = sum(pos.shares * last_known_close[pos.symbol] for pos in open_positions.values())
            equity = cash + open_val
            daily_pnl = equity - prev_equity

            # 2. Register newly triggered shock events on this bar
            for sym, p in prepared.items():
                pos_idx = p.date_to_pos.get(bar_ts)
                if pos_idx is None:
                    continue
                new_ev = shocks_by_sym.get(sym, {}).get(pos_idx)
                if new_ev is not None:
                    active_events[sym] = _ActiveShockEvent(
                        symbol=new_ev.symbol,
                        shock_pos=new_ev.shock_pos,
                        shock_date=new_ev.shock_date,
                        z_score=new_ev.z_score,
                        rvol=new_ev.rvol,
                        dd5=new_ev.dd5,
                        shock_low=new_ev.shock_low,
                        pre_shock_close=new_ev.pre_shock_close,
                        rsi_at_shock=new_ev.rsi_at_shock,
                        attempted=False,
                    )

            # 3. Evaluate shock entries
            for sym in sorted(list(active_events.keys())):
                ev = active_events[sym]
                p = prepared[sym]
                pos_idx = p.date_to_pos.get(bar_ts)
                if pos_idx is None:
                    continue
                bars_since = pos_idx - ev.shock_pos
                if bars_since > 8 or ev.attempted:
                    del active_events[sym]
                    continue
                if sym in open_positions:
                    continue

                bar_close = float(p.closes[pos_idx])
                bar_atr = calculate_atr(
                    p.highs[: pos_idx + 1],
                    p.lows[: pos_idx + 1],
                    p.closes[: pos_idx + 1],
                    period=14,
                )
                if bar_atr <= 0.0:
                    continue

                entry_price = bar_close * (1.0 + self.config.slippage_pct)
                if falling_knife:
                    if bars_since != 0:
                        continue
                    if len(open_positions) >= self.guardian.config.shock_max_positions:
                        continue
                    stop_price = round(max(0.01, ev.shock_low - 0.50 * bar_atr), 2)
                    stop_dist = max(0.01, entry_price - stop_price)
                    target_val = min(
                        equity * self.guardian.config.shock_max_asset_exposure_pct,
                        (equity * self.guardian.config.shock_risk_per_trade_pct / stop_dist) * entry_price,
                        cash * 0.999,
                    )
                    shares = round(target_val / entry_price, 4) if self.config.allow_fractional_shares else float(math.floor(target_val / entry_price))
                    if shares * entry_price < 10.0 or shares <= 0.0:
                        continue
                    cash -= shares * entry_price
                    open_positions[sym] = _OpenShockPosition(
                        symbol=sym,
                        sector=p.sector,
                        entry_date=date_str,
                        entry_price=entry_price,
                        shares=shares,
                        stop_price=stop_price,
                        stop_distance=stop_dist,
                        pre_shock_close=ev.pre_shock_close,
                        highest_price=entry_price,
                    )
                    ev.attempted = True
                    continue

                # Stabilized Guardian-gated Shock Reversal
                if bars_since == 0:
                    continue
                rsi_now = float(p.rsi_series.iloc[pos_idx])
                rsi_prev = float(p.rsi_series.iloc[pos_idx - 1]) if pos_idx > 0 else rsi_now
                shock_ctx = ShockContext(
                    event_classification="TRANSIENT_SOCIAL_SHOCK",
                    analyst_confidence=0.85,
                    independent_sources_count=4,
                    shock_z_score=ev.z_score,
                    shock_rvol=ev.rvol,
                    shock_low=ev.shock_low,
                    bars_since_shock=bars_since,
                    rsi_14_at_shock=ev.rsi_at_shock,
                    rsi_14_now=rsi_now if math.isfinite(rsi_now) else 50.0,
                    rsi_14_prev=rsi_prev if math.isfinite(rsi_prev) else 50.0,
                    today_open=float(p.opens[pos_idx]),
                    today_high=float(p.highs[pos_idx]),
                    today_low=float(p.lows[pos_idx]),
                    today_close=bar_close,
                    spread_pct=0.001,
                    shock_5d_drawdown=ev.dd5,
                    sec_8k_structural_red_flag=False,
                    pre_shock_close=ev.pre_shock_close,
                )
                scale = 1000.0 if self.config.allow_fractional_shares else 1.0
                port_pos = [
                    PortfolioPosition(
                        symbol=op.symbol,
                        sector=op.sector,
                        market_value=op.shares * last_known_close[op.symbol] * scale,
                        shares=op.shares * scale,
                        avg_price=op.entry_price,
                        is_shock_position=True,
                    )
                    for op in open_positions.values()
                ]
                cand = TradeCandidate(
                    symbol=sym,
                    sector=p.sector,
                    entry_price=entry_price,
                    atr=bar_atr,
                    trade_mode="shock_reversal",
                    shock_context=shock_ctx,
                )
                ctx = MarketContext(
                    now=bar_dt,
                    vix=bar_vix,
                    starting_equity=prev_equity * scale,
                    daily_pnl=daily_pnl * scale,
                    available_capital=cash * scale,
                    portfolio_positions=port_pos,
                )
                decision = self.guardian.evaluate(cand, ctx)
                if not decision.approved or decision.recommended_shares <= 0 or decision.position_size is None:
                    vetoed_count += 1
                    continue

                shares = (
                    round(decision.recommended_shares / scale, 4)
                    if self.config.allow_fractional_shares
                    else float(decision.recommended_shares)
                )
                if shares * entry_price > cash:
                    shares = round((cash * 0.999) / entry_price, 4) if self.config.allow_fractional_shares else float(math.floor(cash / entry_price))
                if shares * entry_price < 10.0 or shares <= 0.0:
                    vetoed_count += 1
                    continue

                cash -= shares * entry_price
                open_positions[sym] = _OpenShockPosition(
                    symbol=sym,
                    sector=p.sector,
                    entry_date=date_str,
                    entry_price=entry_price,
                    shares=shares,
                    stop_price=decision.position_size.stop_price,
                    stop_distance=decision.position_size.stop_distance,
                    pre_shock_close=ev.pre_shock_close,
                    highest_price=entry_price,
                )
                ev.attempted = True

            open_val = sum(pos.shares * last_known_close[pos.symbol] for pos in open_positions.values())
            equity = cash + open_val
            equity_curve.append((date_str, equity))
            prev_equity = equity

        full_metrics = compute_backtest_metrics(trades, self.config.initial_capital, equity_curve)
        is_trades = [t for t in trades if t.entry_date <= self.config.is_cutoff_date]
        oos_trades = [t for t in trades if t.entry_date > self.config.is_cutoff_date]
        is_curve = [(d, eq) for d, eq in equity_curve if d <= self.config.is_cutoff_date]
        oos_curve = [(d, eq) for d, eq in equity_curve if d > self.config.is_cutoff_date]
        oos_start_cap = is_curve[-1][1] if is_curve else self.config.initial_capital

        is_metrics = compute_backtest_metrics(is_trades, self.config.initial_capital, is_curve)
        oos_metrics = compute_backtest_metrics(oos_trades, oos_start_cap, oos_curve)
        stop_losses = sum(1 for t in trades if t.exit_reason == "SHOCK_STOP_LOSS")
        sl_rate = (stop_losses / len(trades)) if trades else 0.0

        return AnomalyRunSummary(
            name=name,
            full_metrics=full_metrics,
            is_metrics=is_metrics,
            oos_metrics=oos_metrics,
            stop_loss_rate=sl_rate,
            trades=trades,
            vetoed_entries_count=vetoed_count,
        )

    def run(
        self,
        market_data: Mapping[str, pd.DataFrame],
        vix_series: pd.Series | None = None,
        sector_map: Mapping[str, str] | None = None,
    ) -> AnomalyBacktestReport:
        """Run comparative 5-10y shock-reversal vs falling-knife backtest."""
        prepared, detected, shocks_by_sym = self._prepare_symbols(market_data, sector_map)
        vix_lookup: dict[pd.Timestamp, float] = {}
        if vix_series is not None and not vix_series.empty:
            norm_idx = pd.DatetimeIndex(_normalize_timestamp_index(vix_series.index)).normalize()
            for ts, val in zip(norm_idx, vix_series.to_numpy(dtype=np.float64)):
                if math.isfinite(float(val)):
                    vix_lookup[ts] = float(val)

        shock_rev = self._simulate_mode(
            name="Guardian Shock-Reversal (Stabilized)",
            falling_knife=False,
            prepared=prepared,
            shocks_by_sym=shocks_by_sym,
            vix_lookup=vix_lookup,
        )
        falling = self._simulate_mode(
            name="Falling Knife Baseline (t=0)",
            falling_knife=True,
            prepared=prepared,
            shocks_by_sym=shocks_by_sym,
            vix_lookup=vix_lookup,
        )
        return AnomalyBacktestReport(
            detected_shocks=detected,
            shock_reversal=shock_rev,
            falling_knife=falling,
        )
