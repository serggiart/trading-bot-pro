"""Deterministic position exit rules: trailing ATR ratchet, flash crash guard, and time exit."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from src.execution.client import AlpacaExecutionClient
from src.execution.models import (
    ExecutionConfig,
    ExecutionOrderResult,
    ExitEvaluationResult,
    ManagedPosition,
    ensure_ny_datetime,
)
from src.storage import TradingAuditStore

logger = logging.getLogger(__name__)
NY_TIMEZONE = ZoneInfo("America/New_York")
_STALE_STOP_ERROR_TOKENS = ("404", "not found", "canceled", "cancelled", "expired", "filled", "replaced")


@dataclass(frozen=True, slots=True)
class PeakExhaustionResult:
    """Deterministic peak-exhaustion evaluation shared by PositionManager and BacktestEngine."""

    triggered: bool
    score: float
    peak_gain_pct: float
    current_gain_pct: float
    pullback_from_peak_pct: float
    dyn_pullback_pct: float
    min_activation_pct: float
    cold_start_fallback: bool = False


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def compute_peak_exhaustion_score(
    *,
    entry_price: float,
    current_price: float,
    peak_price: float,
    atr_14: float,
    peak_activation_pct: float = 0.07,
    peak_activation_atr_mult: float = 2.5,
    peak_pullback_pct: float = 0.020,
    peak_pullback_atr_mult: float = 0.85,
    peak_rsi_threshold: float = 70.0,
    peak_score_threshold: float = 70.0,
    ema_20: float | None = None,
    rsi_14: float | None = None,
    prev_rsi_14: float | None = None,
    relative_volume: float | None = None,
) -> PeakExhaustionResult:
    """Compute a deterministic 0-100 peak exhaustion score with volatility-adaptive pullback gate."""
    if (
        entry_price <= 0.0
        or peak_price <= 0.0
        or current_price <= entry_price
        or peak_activation_pct <= 0.0
        or peak_pullback_pct <= 0.0
    ):
        return PeakExhaustionResult(
            triggered=False,
            score=0.0,
            peak_gain_pct=0.0,
            current_gain_pct=0.0,
            pullback_from_peak_pct=0.0,
            dyn_pullback_pct=max(0.0, peak_pullback_pct),
            min_activation_pct=max(0.0, peak_activation_pct),
        )

    atr_pct = (atr_14 / peak_price) if atr_14 > 0.0 else 0.02
    min_activation_pct = max(
        peak_activation_pct,
        (peak_activation_atr_mult * atr_14 / entry_price) if atr_14 > 0.0 else 0.0,
    )
    peak_gain_pct = (peak_price - entry_price) / entry_price
    current_gain_pct = (current_price - entry_price) / entry_price
    pullback_from_peak_pct = max(0.0, (peak_price - current_price) / peak_price)
    dyn_pullback_pct = max(peak_pullback_pct, peak_pullback_atr_mult * atr_pct)

    if (
        peak_gain_pct < min_activation_pct
        or current_gain_pct < 0.5 * min_activation_pct
        or pullback_from_peak_pct < dyn_pullback_pct
    ):
        return PeakExhaustionResult(
            triggered=False,
            score=0.0,
            peak_gain_pct=peak_gain_pct,
            current_gain_pct=current_gain_pct,
            pullback_from_peak_pct=pullback_from_peak_pct,
            dyn_pullback_pct=dyn_pullback_pct,
            min_activation_pct=min_activation_pct,
        )

    # Cold-start fallback when technical indicators are unavailable
    if (
        ema_20 is None
        or not math.isfinite(ema_20)
        or ema_20 <= 0.0
        or rsi_14 is None
        or not math.isfinite(rsi_14)
    ):
        fallback_pb = (
            max(peak_pullback_pct, 1.0 * atr_pct)
            if peak_pullback_atr_mult > 0.0
            else peak_pullback_pct
        )
        triggered = pullback_from_peak_pct >= fallback_pb
        return PeakExhaustionResult(
            triggered=triggered,
            score=100.0 if triggered else 0.0,
            peak_gain_pct=peak_gain_pct,
            current_gain_pct=current_gain_pct,
            pullback_from_peak_pct=pullback_from_peak_pct,
            dyn_pullback_pct=fallback_pb,
            min_activation_pct=min_activation_pct,
            cold_start_fallback=True,
        )

    # F1: Volatility-adjusted pullback from peak (0-35 pts)
    pb_ratio = pullback_from_peak_pct / dyn_pullback_pct if dyn_pullback_pct > 0.0 else 0.0
    f1 = 35.0 * _clamp((pb_ratio - 0.5) / 0.75, 0.0, 1.0)

    # F2: Statistical extension above EMA(20) in ATR units (0-30 pts)
    ext_atr = ((peak_price - ema_20) / atr_14) if (ema_20 > 0.0 and atr_14 > 0.0) else 0.0
    f2 = 30.0 * _clamp((ext_atr - 1.5) / 1.5, 0.0, 1.0)

    # F3: RSI(14) momentum exhaustion + rollover bonus (0-25 pts)
    valid_prev_rsi = (
        prev_rsi_14 is not None and math.isfinite(prev_rsi_14)
    )
    rsi_ref = max(rsi_14, prev_rsi_14) if valid_prev_rsi and prev_rsi_14 is not None else rsi_14
    f3_base = 20.0 * _clamp((rsi_ref - (peak_rsi_threshold - 8.0)) / 12.0, 0.0, 1.0)
    f3_roll = (
        5.0
        if (valid_prev_rsi and prev_rsi_14 is not None and prev_rsi_14 >= peak_rsi_threshold and rsi_14 < prev_rsi_14)
        else 0.0
    )

    # F4: Optional volume climax confirmation (0-10 pts)
    if relative_volume is not None and math.isfinite(relative_volume):
        if relative_volume >= 1.8:
            f4 = 10.0
        elif relative_volume >= 1.3:
            f4 = 5.0
        else:
            f4 = 0.0
    else:
        f4 = 0.0

    score = f1 + f2 + f3_base + f3_roll + f4
    triggered = score >= peak_score_threshold and pullback_from_peak_pct >= dyn_pullback_pct
    return PeakExhaustionResult(
        triggered=triggered,
        score=score,
        peak_gain_pct=peak_gain_pct,
        current_gain_pct=current_gain_pct,
        pullback_from_peak_pct=pullback_from_peak_pct,
        dyn_pullback_pct=dyn_pullback_pct,
        min_activation_pct=min_activation_pct,
        cold_start_fallback=False,
    )


def compute_trailing_stop(
    entry_price: float,
    current_price: float,
    current_stop: float,
    atr_14: float,
    atr_multiplier: float = 2.0,
    highest_price: float | None = None,
) -> float:
    """Compute a monotonic trailing stop that can only ratchet upward."""
    if entry_price <= 0:
        raise ValueError("entry_price must be positive")
    if current_price <= 0:
        raise ValueError("current_price must be positive")
    if current_stop < 0:
        raise ValueError("current_stop must be non-negative")
    if atr_multiplier <= 0:
        raise ValueError("atr_multiplier must be positive")

    if atr_14 <= 0:
        return current_stop

    peak = (
        max(entry_price, current_price)
        if highest_price is None
        else max(entry_price, current_price, highest_price)
    )
    candidate_stop = round(peak - atr_14 * atr_multiplier, 2)
    return max(current_stop, candidate_stop)


def is_flash_crash_triggered(
    entry_price: float,
    current_price: float,
    opened_at: datetime,
    now: datetime,
    window_minutes: float = 5.0,
    drop_pct: float = 0.03,
) -> bool:
    """Return True if price dropped >= drop_pct within window_minutes of entry."""
    if entry_price <= 0:
        raise ValueError("entry_price must be positive")
    if current_price <= 0:
        raise ValueError("current_price must be positive")
    if window_minutes <= 0:
        raise ValueError("window_minutes must be positive")
    if not 0 < drop_pct < 1.0:
        raise ValueError("drop_pct must be in (0, 1.0)")

    opened_ny = ensure_ny_datetime(opened_at)
    now_ny = ensure_ny_datetime(now)
    elapsed_seconds = (now_ny - opened_ny).total_seconds()
    if elapsed_seconds < 0 or elapsed_seconds > window_minutes * 60.0:
        return False

    observed_drop = (entry_price - current_price) / entry_price
    return round(observed_drop, 12) >= drop_pct


_NYSE_OPEN_TIME = time(9, 30)
_NYSE_CLOSE_TIME = time(16, 0)
_NYSE_EARLY_CLOSE_TIME = time(13, 0)


def _nyse_session_close_time(day: date) -> time:
    """Return regular 16:00 ET close or 13:00 ET on scheduled NYSE early-close days."""
    nov_first = date(day.year, 11, 1)
    days_to_thu = (3 - nov_first.weekday()) % 7
    thanksgiving = nov_first + timedelta(days=days_to_thu + 21)
    black_friday = thanksgiving + timedelta(days=1)
    if day == black_friday:
        return _NYSE_EARLY_CLOSE_TIME
    if day.month == 12 and day.day == 24 and day.weekday() < 5:
        return _NYSE_EARLY_CLOSE_TIME
    if day.month == 7 and day.day == 3 and day.weekday() < 5:
        return _NYSE_EARLY_CLOSE_TIME
    return _NYSE_CLOSE_TIME


def compute_market_hours_held(opened_at: datetime, now: datetime) -> float:
    """Compute elapsed NYSE regular trading hours (Mon-Fri 09:30-16:00 ET) between timestamps."""
    start_ny = ensure_ny_datetime(opened_at)
    end_ny = ensure_ny_datetime(now)
    if end_ny <= start_ny:
        return 0.0

    total_seconds = 0.0
    cur_day = start_ny.date()
    end_day = end_ny.date()
    while cur_day <= end_day:
        if cur_day.weekday() < 5:
            session_open = datetime.combine(cur_day, _NYSE_OPEN_TIME, tzinfo=NY_TIMEZONE)
            session_close = datetime.combine(
                cur_day, _nyse_session_close_time(cur_day), tzinfo=NY_TIMEZONE
            )
            seg_start = max(start_ny, session_open)
            seg_end = min(end_ny, session_close)
            if seg_end > seg_start:
                total_seconds += (seg_end - seg_start).total_seconds()
        cur_day += timedelta(days=1)
    return total_seconds / 3600.0


def sanitize_exit_reference_price(
    current_price: float,
    bid_price: float | None,
    max_bid_discount_pct: float = 0.015,
) -> float:
    """Guard against stale/empty IEX stub bids far below last trade price on protective exits."""
    if current_price <= 0:
        raise ValueError("current_price must be positive")
    if bid_price is None or not math.isfinite(bid_price) or bid_price <= 0:
        return float(current_price)
    min_valid_bid = current_price * (1.0 - max_bid_discount_pct)
    if bid_price < min_valid_bid:
        logger.warning(
            "Ignoring abnormally low IEX bid_price %.4f (< %.4f, %.2f%% below current_price %.4f); "
            "using current_price as exit reference",
            bid_price,
            min_valid_bid,
            ((current_price - bid_price) / current_price) * 100.0,
            current_price,
        )
        return float(current_price)
    return float(bid_price)


def is_time_window_expired(
    entry_price: float,
    current_price: float,
    opened_at: datetime,
    now: datetime,
    max_hold_hours: float = 72.0,
    min_target_return_pct: float = 0.01,
    use_market_hours: bool = False,
) -> bool:
    """Return True when a position exceeded max_hold_hours without hitting min_target_return_pct."""
    if entry_price <= 0:
        raise ValueError("entry_price must be positive")
    if current_price <= 0:
        raise ValueError("current_price must be positive")
    if max_hold_hours <= 0:
        raise ValueError("max_hold_hours must be positive")

    opened_ny = ensure_ny_datetime(opened_at)
    now_ny = ensure_ny_datetime(now)
    held_hours = (
        compute_market_hours_held(opened_ny, now_ny)
        if use_market_hours
        else (now_ny - opened_ny).total_seconds() / 3600.0
    )
    if held_hours < max_hold_hours:
        return False

    current_return = (current_price - entry_price) / entry_price
    return round(current_return, 12) < min_target_return_pct


class PositionManager:
    """Evaluates open positions against deterministic exit and trailing-stop rules."""

    def __init__(
        self,
        execution_client: AlpacaExecutionClient,
        audit_store: TradingAuditStore | None = None,
        config: ExecutionConfig | None = None,
    ) -> None:
        self.execution_client = execution_client
        self.audit_store = (
            audit_store if audit_store is not None else execution_client.audit_store
        )
        self.config = config if config is not None else execution_client.config

    def _mirror_order_to_local_store(
        self,
        order_result: ExecutionOrderResult,
        metadata: dict[str, Any],
        created_at: datetime,
    ) -> None:
        """Persist order in PositionManager's audit_store when distinct from client's store."""
        if (
            self.audit_store is None
            or self.audit_store is self.execution_client.audit_store
        ):
            return
        self.audit_store.log_order(
            client_order_id=order_result.client_order_id,
            symbol=order_result.symbol,
            side=order_result.side,
            qty=order_result.qty,
            order_type=order_result.order_type,
            limit_price=order_result.limit_price,
            stop_price=order_result.stop_price,
            status=order_result.status,
            broker_order_id=order_result.broker_order_id,
            metadata=metadata,
            created_at=created_at,
        )

    def evaluate_and_manage(
        self,
        position: ManagedPosition,
        current_price: float,
        bid_price: float | None = None,
        now: datetime | None = None,
        dry_run: bool = False,
        ema_20: float | None = None,
        rsi_14: float | None = None,
        prev_rsi_14: float | None = None,
        relative_volume: float | None = None,
    ) -> ExitEvaluationResult:
        """Evaluate an active position and execute protective exits or stop ratchets."""
        if current_price <= 0:
            raise ValueError("current_price must be positive")
        if bid_price is not None and bid_price <= 0:
            raise ValueError("bid_price must be positive when provided")

        eval_now = ensure_ny_datetime(now)
        opened_ny = ensure_ny_datetime(position.opened_at)
        reference_price = sanitize_exit_reference_price(current_price, bid_price)
        peak = (
            max(position.entry_price, current_price)
            if position.highest_price is None
            else max(position.entry_price, current_price, position.highest_price)
        )

        # 1. 5-Minute Flash Crash Guard
        if is_flash_crash_triggered(
            entry_price=position.entry_price,
            current_price=current_price,
            opened_at=opened_ny,
            now=eval_now,
            window_minutes=self.config.flash_crash_window_minutes,
            drop_pct=self.config.flash_crash_drop_pct,
        ):
            elapsed_minutes = (eval_now - opened_ny).total_seconds() / 60.0
            drop_pct = (position.entry_price - current_price) / position.entry_price
            reason = (
                f"Flash crash guard triggered: {drop_pct:.2%} drop in "
                f"{elapsed_minutes:.2f} min (limit <= {self.config.flash_crash_window_minutes:.2f} min)"
            )
            anomaly_metadata: dict[str, Any] = {
                "anomaly": "flash_crash",
                "exit_type": "EMERGENCY_EXIT",
                "entry_price": position.entry_price,
                "current_price": current_price,
                "drop_pct": round(drop_pct, 6),
                "elapsed_minutes": round(elapsed_minutes, 4),
                "dry_run": dry_run,
            }
            order_result = self.execution_client.submit_limit_sell(
                symbol=position.symbol,
                qty=position.qty,
                reference_price=reference_price,
                slippage_pct=self.config.emergency_slippage_pct,
                dry_run=dry_run,
                reason=reason,
                metadata=anomaly_metadata,
            )
            self._mirror_order_to_local_store(order_result, anomaly_metadata, eval_now)

            if self.audit_store is not None:
                self.audit_store.log_guardian_decision(
                    symbol=position.symbol,
                    action="EMERGENCY_EXIT",
                    approved=False,
                    veto_reasons=[reason],
                    metadata={
                        **anomaly_metadata,
                        "client_order_id": order_result.client_order_id,
                    },
                    decided_at=eval_now,
                )

            return ExitEvaluationResult(
                symbol=position.symbol,
                action="EMERGENCY_EXIT",
                should_exit=True,
                new_stop_price=position.current_stop_price,
                exit_reason=reason,
                order_result=order_result,
            )

        # 2. Trailing Stop Hit
        if current_price <= position.current_stop_price:
            reason = (
                f"Trailing stop triggered: current_price {current_price:.2f} "
                f"<= stop {position.current_stop_price:.2f}"
            )
            stop_metadata: dict[str, Any] = {
                "exit_type": "TRAILING_STOP_EXIT",
                "stop_price": position.current_stop_price,
                "current_price": current_price,
                "dry_run": dry_run,
            }
            order_result = self.execution_client.submit_limit_sell(
                symbol=position.symbol,
                qty=position.qty,
                reference_price=reference_price,
                slippage_pct=self.config.exit_slippage_pct,
                dry_run=dry_run,
                reason=reason,
                metadata=stop_metadata,
            )
            self._mirror_order_to_local_store(order_result, stop_metadata, eval_now)
            return ExitEvaluationResult(
                symbol=position.symbol,
                action="TRAILING_STOP_EXIT",
                should_exit=True,
                new_stop_price=position.current_stop_price,
                exit_reason=reason,
                order_result=order_result,
            )

        # 2b. Take-Profit Target Exit (protects standalone STOP_LIMIT positions without bracket TP leg)
        if (
            self.config.enable_take_profit_exit
            and self.config.take_profit_atr_multiplier > 0.0
            and position.atr_14 > 0.0
        ):
            target_price = round(
                position.entry_price
                + self.config.take_profit_atr_multiplier * position.atr_14,
                2,
            )
            if current_price >= target_price:
                gain_pct = (current_price - position.entry_price) / position.entry_price
                reason = (
                    f"Take-profit target reached: current_price {current_price:.2f} "
                    f">= target {target_price:.2f} (+{gain_pct:.2%})"
                )
                tp_metadata: dict[str, Any] = {
                    "exit_type": "TAKE_PROFIT_EXIT",
                    "entry_price": position.entry_price,
                    "target_price": target_price,
                    "current_price": current_price,
                    "return_pct": round(gain_pct, 6),
                    "dry_run": dry_run,
                }
                order_result = self.execution_client.submit_limit_sell(
                    symbol=position.symbol,
                    qty=position.qty,
                    reference_price=reference_price,
                    slippage_pct=self.config.exit_slippage_pct,
                    dry_run=dry_run,
                    reason=reason,
                    metadata=tp_metadata,
                )
                self._mirror_order_to_local_store(order_result, tp_metadata, eval_now)
                return ExitEvaluationResult(
                    symbol=position.symbol,
                    action="TAKE_PROFIT_EXIT",
                    should_exit=True,
                    new_stop_price=position.current_stop_price,
                    exit_reason=reason,
                    order_result=order_result,
                )

        # 2c. Peak Exhaustion / Partial 50% Take-Profit (locks gains at local peak rollover)
        peak_gain_pct = (
            (peak - position.entry_price) / position.entry_price
            if position.entry_price > 0
            else 0.0
        )
        if (
            not position.partial_take_profit_done
            and self.config.peak_activation_pct > 0.0
            and self.config.peak_pullback_pct > 0.0
            and current_price > position.entry_price
        ):
            peak_eval = compute_peak_exhaustion_score(
                entry_price=position.entry_price,
                current_price=current_price,
                peak_price=peak,
                atr_14=position.atr_14,
                peak_activation_pct=self.config.peak_activation_pct,
                peak_activation_atr_mult=self.config.peak_activation_atr_mult,
                peak_pullback_pct=self.config.peak_pullback_pct,
                peak_pullback_atr_mult=self.config.peak_pullback_atr_mult,
                peak_rsi_threshold=self.config.peak_rsi_threshold,
                peak_score_threshold=self.config.peak_score_threshold,
                ema_20=ema_20,
                rsi_14=rsi_14,
                prev_rsi_14=prev_rsi_14,
                relative_volume=relative_volume,
            )
            if peak_eval.triggered:
                realized_gain_pct = (current_price - position.entry_price) / position.entry_price
                is_fractional = abs(float(position.qty) - round(float(position.qty))) > 1e-6
                do_partial = False
                sell_qty = float(position.qty)
                rem_qty = 0.0
                if self.config.partial_take_profit_pct > 0.0:
                    candidate_sell = (
                        round(float(position.qty) * self.config.partial_take_profit_pct, 4)
                        if is_fractional
                        else float(math.floor(float(position.qty) * self.config.partial_take_profit_pct))
                    )
                    candidate_rem = round(float(position.qty) - candidate_sell, 4)
                    min_runner = max(10.0, self.config.min_runner_notional)
                    if (
                        candidate_sell > 0.0
                        and candidate_rem > 0.0
                        and candidate_sell * current_price >= 10.0
                        and candidate_rem * current_price >= min_runner
                    ):
                        do_partial = True
                        sell_qty = candidate_sell
                        rem_qty = candidate_rem

                if do_partial:
                    runner_mult = (
                        self.config.runner_trailing_atr_mult
                        if self.config.runner_trailing_atr_mult > 0.0
                        else self.config.trailing_atr_multiplier
                    )
                    runner_stop_candidates = [
                        position.current_stop_price,
                        round(position.entry_price * 1.005, 2),
                    ]
                    if position.atr_14 > 0.0:
                        runner_stop_candidates.append(round(peak - runner_mult * position.atr_14, 2))
                    runner_stop = max(runner_stop_candidates)
                    reason = (
                        f"Peak partial take-profit ({self.config.partial_take_profit_pct:.0%}, "
                        f"score={peak_eval.score:.1f}): peak {peak:.2f} (+{peak_eval.peak_gain_pct:.2%}) "
                        f"pulled back {peak_eval.pullback_from_peak_pct:.2%} >= {peak_eval.dyn_pullback_pct:.2%} "
                        f"to {current_price:.2f} (+{realized_gain_pct:.2%}); runner qty={rem_qty} stop={runner_stop:.2f}"
                    )
                    partial_metadata: dict[str, Any] = {
                        "exit_type": "PEAK_PARTIAL_EXIT",
                        "entry_price": position.entry_price,
                        "highest_price": peak,
                        "current_price": current_price,
                        "peak_score": round(peak_eval.score, 2),
                        "peak_gain_pct": round(peak_eval.peak_gain_pct, 6),
                        "pullback_from_peak_pct": round(peak_eval.pullback_from_peak_pct, 6),
                        "dyn_pullback_pct": round(peak_eval.dyn_pullback_pct, 6),
                        "return_pct": round(realized_gain_pct, 6),
                        "remaining_qty": rem_qty,
                        "runner_stop": runner_stop,
                        "dry_run": dry_run,
                    }
                    order_result = self.execution_client.submit_limit_sell(
                        symbol=position.symbol,
                        qty=sell_qty,
                        reference_price=reference_price,
                        slippage_pct=self.config.exit_slippage_pct,
                        dry_run=dry_run,
                        reason=reason,
                        metadata=partial_metadata,
                    )
                    self._mirror_order_to_local_store(order_result, partial_metadata, eval_now)

                    had_broker_stop = bool(position.stop_order_id)
                    position.qty = rem_qty
                    position.partial_take_profit_done = True
                    position.highest_price = peak
                    position.current_stop_price = runner_stop
                    clear_stop = False
                    rem_is_whole = abs(rem_qty - round(rem_qty)) <= 1e-6
                    if had_broker_stop and not dry_run:
                        if rem_is_whole and hasattr(self.execution_client, "submit_protective_stop_limit"):
                            try:
                                new_stop_res = self.execution_client.submit_protective_stop_limit(
                                    symbol=position.symbol,
                                    qty=rem_qty,
                                    stop_price=runner_stop,
                                    dry_run=False,
                                )
                                new_stop_id = getattr(new_stop_res, "broker_order_id", None)
                                if isinstance(new_stop_id, str) and new_stop_id.strip():
                                    position.stop_order_id = new_stop_id.strip()
                                else:
                                    position.stop_order_id = None
                                    clear_stop = True
                            except Exception as exc:
                                logger.warning(
                                    "Could not re-attach runner stop for %s after partial exit: %s",
                                    position.symbol,
                                    exc,
                                )
                                position.stop_order_id = None
                                clear_stop = True
                        else:
                            position.stop_order_id = None
                            clear_stop = True

                    if not dry_run and self.audit_store is not None:
                        self.audit_store.upsert_position_state(
                            symbol=position.symbol,
                            qty=rem_qty,
                            entry_price=position.entry_price,
                            current_stop_price=runner_stop,
                            atr_14=position.atr_14,
                            opened_at=opened_ny,
                            highest_price=peak,
                            stop_order_id=position.stop_order_id,
                            client_order_id=position.client_order_id,
                            updated_at=eval_now,
                            clear_stop_order_id=clear_stop,
                            partial_take_profit_done=True,
                        )

                    return ExitEvaluationResult(
                        symbol=position.symbol,
                        action="PEAK_PARTIAL_EXIT",
                        should_exit=True,
                        new_stop_price=runner_stop,
                        exit_reason=reason,
                        order_result=order_result,
                    )

                reason = (
                    f"Peak exhaustion detected (score={peak_eval.score:.1f}): peak {peak:.2f} "
                    f"(+{peak_eval.peak_gain_pct:.2%}) pulled back {peak_eval.pullback_from_peak_pct:.2%} "
                    f"to {current_price:.2f} (+{realized_gain_pct:.2%} locked)"
                )
                peak_metadata: dict[str, Any] = {
                    "exit_type": "PEAK_EXHAUSTION_EXIT",
                    "entry_price": position.entry_price,
                    "highest_price": peak,
                    "current_price": current_price,
                    "peak_score": round(peak_eval.score, 2),
                    "peak_gain_pct": round(peak_eval.peak_gain_pct, 6),
                    "pullback_from_peak_pct": round(peak_eval.pullback_from_peak_pct, 6),
                    "dyn_pullback_pct": round(peak_eval.dyn_pullback_pct, 6),
                    "return_pct": round(realized_gain_pct, 6),
                    "dry_run": dry_run,
                }
                order_result = self.execution_client.submit_limit_sell(
                    symbol=position.symbol,
                    qty=position.qty,
                    reference_price=reference_price,
                    slippage_pct=self.config.exit_slippage_pct,
                    dry_run=dry_run,
                    reason=reason,
                    metadata=peak_metadata,
                )
                self._mirror_order_to_local_store(order_result, peak_metadata, eval_now)
                return ExitEvaluationResult(
                    symbol=position.symbol,
                    action="PEAK_EXHAUSTION_EXIT",
                    should_exit=True,
                    new_stop_price=position.current_stop_price,
                    exit_reason=reason,
                    order_result=order_result,
                )

        # 3. Time-Window Exit (Opportunity Cost Guard)
        if is_time_window_expired(
            entry_price=position.entry_price,
            current_price=current_price,
            opened_at=opened_ny,
            now=eval_now,
            max_hold_hours=self.config.max_hold_hours,
            min_target_return_pct=self.config.min_target_return_pct,
            use_market_hours=self.config.use_market_hours_for_time_exit,
        ):
            held_hours = (
                compute_market_hours_held(opened_ny, eval_now)
                if self.config.use_market_hours_for_time_exit
                else (eval_now - opened_ny).total_seconds() / 3600.0
            )
            hours_unit = "market h" if self.config.use_market_hours_for_time_exit else "h"
            current_return = (current_price - position.entry_price) / position.entry_price
            reason = (
                f"Time window expired after {held_hours:.2f}{hours_unit} with return "
                f"{current_return:.2%} < {self.config.min_target_return_pct:.2%}"
            )
            time_metadata: dict[str, Any] = {
                "exit_type": "TIME_EXIT",
                "entry_price": position.entry_price,
                "current_price": current_price,
                "held_hours": round(held_hours, 4),
                "use_market_hours": self.config.use_market_hours_for_time_exit,
                "return_pct": round(current_return, 6),
                "dry_run": dry_run,
            }
            order_result = self.execution_client.submit_limit_sell(
                symbol=position.symbol,
                qty=position.qty,
                reference_price=reference_price,
                slippage_pct=self.config.exit_slippage_pct,
                dry_run=dry_run,
                reason=reason,
                metadata=time_metadata,
            )
            self._mirror_order_to_local_store(order_result, time_metadata, eval_now)
            return ExitEvaluationResult(
                symbol=position.symbol,
                action="TIME_EXIT",
                should_exit=True,
                new_stop_price=position.current_stop_price,
                exit_reason=reason,
                order_result=order_result,
            )

        # 4. Trailing Stop Upward Ratchet
        previous_highest = (
            position.highest_price
            if position.highest_price is not None
            else position.entry_price
        )
        effective_trail_mult = (
            self.config.runner_trailing_atr_mult
            if (position.partial_take_profit_done and self.config.runner_trailing_atr_mult > 0.0)
            else self.config.trailing_atr_multiplier
        )
        new_stop = compute_trailing_stop(
            entry_price=position.entry_price,
            current_price=current_price,
            current_stop=position.current_stop_price,
            atr_14=position.atr_14,
            atr_multiplier=effective_trail_mult,
            highest_price=position.highest_price,
        )
        if (
            self.config.max_stop_loss_pct > 0.0
            and position.entry_price > 0.0
        ):
            max_loss_floor = round(
                position.entry_price * (1.0 - self.config.max_stop_loss_pct), 2
            )
            if current_price > round(max_loss_floor * 1.005, 2):
                new_stop = max(new_stop, max_loss_floor)
        if (
            self.config.breakeven_trigger_pct > 0.0
            and peak_gain_pct >= self.config.breakeven_trigger_pct
        ):
            breakeven_floor = round(position.entry_price * 1.002, 2)
            new_stop = max(new_stop, breakeven_floor)
        position.highest_price = peak

        if new_stop > position.current_stop_price:
            cleared_stale_stop = False
            if position.stop_order_id:
                try:
                    replaced_stop = self.execution_client.update_stop_order(
                        stop_order_id=position.stop_order_id,
                        new_stop_price=new_stop,
                        dry_run=dry_run,
                    )
                    if isinstance(replaced_stop, str) and replaced_stop.strip():
                        position.stop_order_id = replaced_stop.strip()
                    else:
                        new_broker_id = getattr(replaced_stop, "broker_order_id", None) or getattr(
                            replaced_stop, "id", None
                        )
                        if isinstance(new_broker_id, str) and new_broker_id.strip():
                            position.stop_order_id = new_broker_id.strip()
                except Exception as exc:
                    err_text = str(exc).lower()
                    logger.warning(
                        "Failed to replace broker stop %s for %s (%s); keeping local trailing stop %.2f active",
                        position.stop_order_id,
                        position.symbol,
                        exc,
                        new_stop,
                    )
                    if any(token in err_text for token in _STALE_STOP_ERROR_TOKENS):
                        position.stop_order_id = None
                        cleared_stale_stop = True
            position.current_stop_price = new_stop
            if not dry_run and self.audit_store is not None:
                self.audit_store.upsert_position_state(
                    symbol=position.symbol,
                    qty=position.qty,
                    entry_price=position.entry_price,
                    current_stop_price=new_stop,
                    atr_14=position.atr_14,
                    opened_at=opened_ny,
                    highest_price=peak,
                    stop_order_id=position.stop_order_id,
                    client_order_id=position.client_order_id,
                    updated_at=eval_now,
                    clear_stop_order_id=cleared_stale_stop,
                    partial_take_profit_done=position.partial_take_profit_done,
                )
            return ExitEvaluationResult(
                symbol=position.symbol,
                action="TRAIL_UPDATE",
                should_exit=False,
                new_stop_price=new_stop,
            )

        # 5. Hold (still persist new intraday highs so trailing memory survives restarts)
        if not dry_run and self.audit_store is not None and peak > previous_highest:
            self.audit_store.upsert_position_state(
                symbol=position.symbol,
                qty=position.qty,
                entry_price=position.entry_price,
                current_stop_price=position.current_stop_price,
                atr_14=position.atr_14,
                opened_at=opened_ny,
                highest_price=peak,
                stop_order_id=position.stop_order_id,
                client_order_id=position.client_order_id,
                updated_at=eval_now,
                partial_take_profit_done=position.partial_take_profit_done,
            )
        return ExitEvaluationResult(
            symbol=position.symbol,
            action="HOLD",
            should_exit=False,
            new_stop_price=position.current_stop_price,
        )
