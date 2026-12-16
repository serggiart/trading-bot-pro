"""Pure deterministic risk rules for the Risk Guardian."""

from __future__ import annotations

import math
from datetime import datetime, time
from typing import Any, Iterable, Mapping, Sequence

from src.guardian.models import (
    DefensiveExitDecision,
    GuardianConfig,
    RuleResult,
    ShockContext,
    normalize_to_ny,
)


def _is_finite(value: Any) -> bool:
    """Return True if value is a finite int/float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_vix_regime(vix: float, max_vix: float = 30.0) -> RuleResult:
    """Block trades when VIX exceeds max_vix or is invalid/negative/NaN.

    Boundary behavior: vix == max_vix (e.g., 30.0) is allowed.
    """
    rule_name = "vix_regime"
    if not _is_finite(max_vix) or max_vix <= 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid max_vix threshold: {max_vix!r}",
            details={"vix": vix, "max_vix": max_vix},
        )

    if not _is_finite(vix) or vix < 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid or negative VIX reading: {vix!r}",
            details={"vix": vix, "max_vix": max_vix},
        )

    if vix > max_vix:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"VIX {vix:.2f} exceeds maximum allowed threshold {max_vix:.2f}",
            details={"vix": vix, "max_vix": max_vix},
        )

    return RuleResult(
        rule_name=rule_name,
        passed=True,
        reason=f"VIX {vix:.2f} is within allowed regime (<= {max_vix:.2f})",
        details={"vix": vix, "max_vix": max_vix},
    )


def _build_correlation_lookup(
    correlation_matrix: Mapping[tuple[str, str], float] | Mapping[str, float],
) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    """Normalize pair-keyed and symbol-keyed correlation mappings to uppercase."""
    pair_map: dict[tuple[str, str], float] = {}
    symbol_map: dict[str, float] = {}

    for key, value in correlation_matrix.items():
        if isinstance(key, tuple) and len(key) == 2:
            a = str(key[0]).strip().upper()
            b = str(key[1]).strip().upper()
            pair_map[(a, b)] = value
        elif isinstance(key, str):
            symbol_map[key.strip().upper()] = value

    return pair_map, symbol_map


def check_sector_correlation(
    candidate_symbol: str,
    current_portfolio_symbols: Iterable[str],
    correlation_matrix: Mapping[tuple[str, str], float] | Mapping[str, float],
    max_correlation: float = 0.75,
) -> RuleResult:
    """Block trades if candidate is already held or correlates > max_correlation with holdings.

    Supports both tuple-keyed matrices {(a, b): corr} (checked symmetrically) and
    single-symbol mappings {held_symbol: corr}. Boundary correlation == max_correlation passes.
    """
    rule_name = "sector_correlation"
    candidate = str(candidate_symbol).strip().upper()
    if not candidate:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason="Candidate symbol must not be empty",
            details={"candidate": candidate_symbol},
        )

    if not _is_finite(max_correlation) or max_correlation < 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid max_correlation threshold: {max_correlation!r}",
            details={"candidate": candidate, "max_correlation": max_correlation},
        )

    held_symbols = [
        str(sym).strip().upper()
        for sym in current_portfolio_symbols
        if sym is not None and str(sym).strip()
    ]

    if candidate in held_symbols:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Candidate {candidate} is already present in the portfolio",
            details={"candidate": candidate, "duplicate": True},
        )

    if not held_symbols:
        return RuleResult(
            rule_name=rule_name,
            passed=True,
            reason=f"No existing portfolio holdings to correlate against {candidate}",
            details={"candidate": candidate, "max_observed_correlation": 0.0},
        )

    pair_map, symbol_map = _build_correlation_lookup(correlation_matrix)
    breaches: list[dict[str, Any]] = []
    invalid_entries: list[dict[str, Any]] = []
    max_observed: float | None = None

    for held in held_symbols:
        corr: float | None = None
        if (candidate, held) in pair_map:
            corr = pair_map[(candidate, held)]
        elif (held, candidate) in pair_map:
            corr = pair_map[(held, candidate)]
        elif held in symbol_map:
            corr = symbol_map[held]

        if corr is None:
            continue

        if not _is_finite(corr):
            invalid_entries.append({"symbol": held, "correlation": corr})
            continue

        if max_observed is None or corr > max_observed:
            max_observed = corr

        if corr > max_correlation:
            breaches.append({"symbol": held, "correlation": corr})

    if invalid_entries:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid non-finite correlation value for {candidate}: {invalid_entries}",
            details={"candidate": candidate, "invalid_entries": invalid_entries},
        )

    if breaches:
        breach_desc = ", ".join(f"{b['symbol']} ({b['correlation']:.2f})" for b in breaches)
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=(
                f"Correlation of {candidate} exceeds {max_correlation:.2f} with: {breach_desc}"
            ),
            details={
                "candidate": candidate,
                "max_correlation": max_correlation,
                "breaches": breaches,
                "max_observed_correlation": max_observed,
            },
        )

    return RuleResult(
        rule_name=rule_name,
        passed=True,
        reason=(
            f"Correlation check passed for {candidate} "
            f"(max observed: {max_observed:.2f} <= {max_correlation:.2f})"
            if max_observed is not None
            else f"Correlation check passed for {candidate} (no conflicting pairs)"
        ),
        details={
            "candidate": candidate,
            "max_correlation": max_correlation,
            "max_observed_correlation": max_observed,
        },
    )


def check_economic_calendar(
    now: datetime,
    earnings_dates: Sequence[datetime] | None = None,
    fed_dates: Sequence[datetime] | None = None,
    blackout_hours: float = 24.0,
) -> RuleResult:
    """Block trades when an Earnings or Fed decision occurs within [0, blackout_hours] ahead.

    All timestamps are strictly normalized to America/New_York before comparison.
    """
    rule_name = "economic_calendar"
    if not _is_finite(blackout_hours) or blackout_hours < 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid blackout_hours threshold: {blackout_hours!r}",
            details={"blackout_hours": blackout_hours},
        )

    now_ny = normalize_to_ny(now)
    events: list[tuple[str, datetime]] = []
    if earnings_dates:
        events.extend(("Earnings", dt) for dt in earnings_dates)
    if fed_dates:
        events.extend(("Fed", dt) for dt in fed_dates)

    blocking_events: list[dict[str, Any]] = []
    for event_type, raw_dt in events:
        event_ny = normalize_to_ny(raw_dt)
        delta_hours = (event_ny - now_ny).total_seconds() / 3600.0
        if 0.0 <= delta_hours <= blackout_hours:
            blocking_events.append(
                {
                    "type": event_type,
                    "event_time_ny": event_ny.isoformat(),
                    "hours_until_event": delta_hours,
                }
            )

    if blocking_events:
        summary = "; ".join(
            f"{e['type']} in {e['hours_until_event']:.2f}h ({e['event_time_ny']})"
            for e in blocking_events
        )
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Economic calendar blackout ({blackout_hours:.1f}h): {summary}",
            details={
                "now_ny": now_ny.isoformat(),
                "blackout_hours": blackout_hours,
                "blocking_events": blocking_events,
            },
        )

    return RuleResult(
        rule_name=rule_name,
        passed=True,
        reason=f"No Earnings or Fed events within the next {blackout_hours:.1f}h (America/New_York)",
        details={"now_ny": now_ny.isoformat(), "blackout_hours": blackout_hours},
    )


def check_circuit_breaker(
    daily_pnl: float,
    starting_equity: float,
    max_daily_drawdown_pct: float = 0.03,
) -> RuleResult:
    """Block trades when daily drawdown reaches or exceeds max_daily_drawdown_pct."""
    rule_name = "circuit_breaker"
    if not (
        _is_finite(daily_pnl)
        and _is_finite(starting_equity)
        and _is_finite(max_daily_drawdown_pct)
    ):
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason="Invalid non-finite input for daily circuit breaker check",
            details={
                "daily_pnl": daily_pnl,
                "starting_equity": starting_equity,
                "max_daily_drawdown_pct": max_daily_drawdown_pct,
            },
        )

    if starting_equity <= 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Starting equity must be strictly positive (got {starting_equity:.2f})",
            details={"starting_equity": starting_equity},
        )

    if max_daily_drawdown_pct <= 0.0:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=f"Invalid max_daily_drawdown_pct threshold: {max_daily_drawdown_pct!r}",
            details={"max_daily_drawdown_pct": max_daily_drawdown_pct},
        )

    drawdown_pct = max(0.0, -daily_pnl / starting_equity)
    if drawdown_pct >= max_daily_drawdown_pct - 1e-12:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason=(
                f"Daily circuit breaker triggered: drawdown {drawdown_pct:.2%} "
                f">= limit {max_daily_drawdown_pct:.2%}"
            ),
            details={
                "daily_pnl": daily_pnl,
                "starting_equity": starting_equity,
                "drawdown_pct": drawdown_pct,
                "max_daily_drawdown_pct": max_daily_drawdown_pct,
            },
        )

    return RuleResult(
        rule_name=rule_name,
        passed=True,
        reason=(
            f"Daily drawdown {drawdown_pct:.2%} is below circuit breaker limit "
            f"{max_daily_drawdown_pct:.2%}"
        ),
        details={
            "daily_pnl": daily_pnl,
            "starting_equity": starting_equity,
            "drawdown_pct": drawdown_pct,
            "max_daily_drawdown_pct": max_daily_drawdown_pct,
        },
    )


def check_shock_reversal_entry(
    *,
    entry_price: float,
    atr: float,
    vix: float,
    shock_context: ShockContext | None,
    max_vix: float = 30.0,
    max_stop_loss_pct: float = 0.08,
    min_confidence: float = 0.75,
    min_sources: int = 3,
    max_spread_pct: float = 0.005,
) -> RuleResult:
    """Deterministic anti-falling-knife & taxonomy gate for shock_reversal entries."""
    rule_name = "shock_reversal_entry"
    if shock_context is None:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason="Missing ShockContext for shock_reversal trade_mode",
        )

    reasons: list[str] = []
    if not _is_finite(vix) or vix < 0.0 or vix > max_vix:
        reasons.append(f"VIX {vix} exceeds shock ceiling {max_vix:.2f}")

    if shock_context.sec_8k_structural_red_flag:
        reasons.append("Deterministic SEC 8-K structural red flag active (hard veto)")

    classification = str(shock_context.event_classification or "").strip().upper()
    if classification != "TRANSIENT_SOCIAL_SHOCK":
        reasons.append(
            f"Event classification '{classification or 'NONE'}' is not TRANSIENT_SOCIAL_SHOCK"
        )
    if not _is_finite(shock_context.analyst_confidence) or shock_context.analyst_confidence < min_confidence:
        reasons.append(
            f"Analyst confidence {shock_context.analyst_confidence:.2f} < {min_confidence:.2f}"
        )
    if shock_context.independent_sources_count < min_sources:
        reasons.append(
            f"Independent sources {shock_context.independent_sources_count} < {min_sources}"
        )

    # Fundamental solvency check when provided (replaces rigid SMA_200 requirement per 10Y study)
    if shock_context.free_cash_flow is not None:
        if not _is_finite(shock_context.free_cash_flow) or shock_context.free_cash_flow <= 0.0:
            reasons.append(
                f"Fundamental solvency failed: free_cash_flow {shock_context.free_cash_flow} <= 0"
            )
    if shock_context.debt_to_equity is not None:
        if (
            not _is_finite(shock_context.debt_to_equity)
            or shock_context.debt_to_equity < 0.0
            or shock_context.debt_to_equity > 2.0
        ):
            reasons.append(
                f"Fundamental solvency failed: debt_to_equity {shock_context.debt_to_equity} outside [0, 2.0]"
            )

    # Capitulation signature: (z <= -3.0 or 5d_dd <= -8%) AND RVOL >= 2.5
    has_magnitude = (
        (_is_finite(shock_context.shock_z_score) and shock_context.shock_z_score <= -3.0)
        or (_is_finite(shock_context.shock_5d_drawdown) and shock_context.shock_5d_drawdown <= -0.08)
    )
    if not has_magnitude:
        reasons.append(
            f"Insufficient shock magnitude (z={shock_context.shock_z_score:.2f}, 5d_dd={shock_context.shock_5d_drawdown:.2%})"
        )
    if not _is_finite(shock_context.shock_rvol) or shock_context.shock_rvol < 2.5:
        reasons.append(f"Insufficient capitulation volume: shock_rvol {shock_context.shock_rvol:.2f} < 2.50")

    # Anti-falling-knife confirmation (never day 0)
    bars = shock_context.bars_since_shock
    if bars <= 0:
        reasons.append("Falling-knife veto: bars_since_shock == 0 (never buy on shock day)")
    else:
        valid_window_and_oversold = (
            (2 <= bars <= 8 and shock_context.rsi_14_at_shock < 35.0)
            or (1 <= bars <= 8 and shock_context.rsi_14_at_shock < 30.0)
        )
        if not valid_window_and_oversold:
            reasons.append(
                f"Stabilization window/oversold unmet (bars={bars}, rsi_at_shock={shock_context.rsi_14_at_shock:.2f})"
            )

    if not (
        _is_finite(shock_context.rsi_14_now)
        and _is_finite(shock_context.rsi_14_prev)
        and shock_context.rsi_14_now > shock_context.rsi_14_prev
    ):
        reasons.append(
            f"RSI turning up required: rsi_now {shock_context.rsi_14_now:.2f} <= rsi_prev {shock_context.rsi_14_prev:.2f}"
        )

    day_range = max(shock_context.today_high - shock_context.today_low, 1e-6)
    ibs = (shock_context.today_close - shock_context.today_low) / day_range
    if not (shock_context.today_close > shock_context.today_open and ibs >= 0.50):
        reasons.append(
            f"Reversal candle required: close > open and IBS >= 0.50 (got IBS={ibs:.2f})"
        )

    if shock_context.shock_low <= 0.0:
        reasons.append("Invalid non-positive shock_low")
    elif not (entry_price > shock_context.shock_low and shock_context.today_low >= shock_context.shock_low * 0.995):
        reasons.append(
            f"Shock floor breached: entry={entry_price:.2f}, today_low={shock_context.today_low:.2f}, shock_low={shock_context.shock_low:.2f}"
        )

    if not _is_finite(shock_context.spread_pct) or shock_context.spread_pct < 0.0 or shock_context.spread_pct > max_spread_pct:
        reasons.append(
            f"Spread {shock_context.spread_pct:.4%} exceeds shock limit {max_spread_pct:.4%}"
        )

    # Hard event-low stop & max stop distance <= 8%
    shock_stop_price = 0.0
    stop_pct = 1.0
    if _is_finite(entry_price) and entry_price > 0.0 and _is_finite(atr) and atr > 0.0 and shock_context.shock_low > 0.0:
        shock_stop_price = round(
            max(0.01, shock_context.shock_low - shock_context.shock_stop_atr_mult * atr),
            2,
        )
        if shock_stop_price >= entry_price:
            reasons.append(f"Computed shock_stop_price {shock_stop_price:.2f} >= entry_price {entry_price:.2f}")
        else:
            stop_pct = (entry_price - shock_stop_price) / entry_price
            if stop_pct > max_stop_loss_pct + 1e-12:
                reasons.append(
                    f"Shock stop distance {stop_pct:.2%} exceeds maximum {max_stop_loss_pct:.2%}"
                )
    else:
        reasons.append("Invalid entry_price, atr, or shock_low for shock stop calculation")

    if reasons:
        return RuleResult(
            rule_name=rule_name,
            passed=False,
            reason="; ".join(reasons),
            details={
                "shock_stop_price": shock_stop_price,
                "stop_pct": stop_pct,
                "ibs": ibs,
                "bars_since_shock": bars,
            },
        )

    return RuleResult(
        rule_name=rule_name,
        passed=True,
        reason=(
            f"Shock reversal confirmed (bars={bars}, IBS={ibs:.2f}, "
            f"shock_stop={shock_stop_price:.2f}, stop_pct={stop_pct:.2%})"
        ),
        details={
            "shock_stop_price": shock_stop_price,
            "stop_pct": stop_pct,
            "ibs": ibs,
            "bars_since_shock": bars,
        },
    )


def check_defensive_shock_exit(
    *,
    entry_price: float,
    current_price: float,
    current_stop_price: float,
    atr_14: float,
    qty: float,
    intraday_drop_pct: float = 0.0,
    intraday_rvol: float = 0.0,
    news_velocity_spike: bool = False,
    sentiment_score: float | None = None,
    event_classification: str | None = None,
    analyst_confidence: float = 0.0,
    independent_sources_count: int = 0,
    sec_8k_structural_red_flag: bool = False,
    now: datetime | None = None,
) -> DefensiveExitDecision:
    """Deterministic defensive shock protection for already-open positions (Triggers A, B, C)."""
    # Trigger B: Confirmed STRUCTURAL_IMPAIRMENT or deterministic SEC 8-K red flag
    if sec_8k_structural_red_flag:
        return DefensiveExitDecision(
            action="DEFENSIVE_SHOCK_EXIT",
            triggered=True,
            reason="Trigger B: Deterministic SEC EDGAR 8-K structural red flag on open position",
            details={"trigger": "B_sec_8k"},
        )
    classification = str(event_classification or "").strip().upper()
    if (
        classification == "STRUCTURAL_IMPAIRMENT"
        and _is_finite(analyst_confidence)
        and analyst_confidence >= 0.75
        and independent_sources_count >= 2
    ):
        return DefensiveExitDecision(
            action="DEFENSIVE_SHOCK_EXIT",
            triggered=True,
            reason=(
                f"Trigger B: Confirmed STRUCTURAL_IMPAIRMENT "
                f"(confidence={analyst_confidence:.2f}, sources={independent_sources_count})"
            ),
            details={"trigger": "B_llm_structural"},
        )

    # Trigger A: Zero-latency microstructure drop + volume explosion
    if entry_price > 0.0 and current_price > 0.0:
        drop_threshold = max(0.04, (2.0 * atr_14 / entry_price) if atr_14 > 0.0 else 0.04)
        if intraday_drop_pct <= -drop_threshold and intraday_rvol >= 3.0:
            if news_velocity_spike and sentiment_score is not None and sentiment_score <= -0.50:
                return DefensiveExitDecision(
                    action="DEFENSIVE_SHOCK_EXIT",
                    triggered=True,
                    reason=(
                        f"Trigger A: Severe intraday drop {intraday_drop_pct:.2%} with RVOL {intraday_rvol:.2f}x "
                        f"and negative news spike (sentiment={sentiment_score:.2f})"
                    ),
                    details={"trigger": "A_microstructure_news"},
                )
            tightened = round(max(current_stop_price, current_price * 0.99), 2)
            return DefensiveExitDecision(
                action="TIGHTEN_STOP",
                triggered=True,
                reason=(
                    f"Trigger A: Severe intraday drop {intraday_drop_pct:.2%} with RVOL {intraday_rvol:.2f}x "
                    f"(no confirmed structural news yet) -> tightening stop to {tightened:.2f}"
                ),
                suggested_stop_price=tightened,
                details={"trigger": "A_tighten_stop"},
            )

    # Trigger C: Pre-close guard (15:50 ET+) for fractional positions without broker GTC stop
    is_fractional = abs(float(qty) - round(float(qty))) > 1e-6
    if (
        is_fractional
        and now is not None
        and news_velocity_spike
        and sentiment_score is not None
        and sentiment_score <= -0.35
    ):
        ny_now = normalize_to_ny(now)
        if ny_now.time() >= time(15, 50):
            rem_notional = (float(qty) * 0.50) * current_price
            if rem_notional < 10.0:
                return DefensiveExitDecision(
                    action="DEFENSIVE_SHOCK_EXIT",
                    triggered=True,
                    reason=(
                        f"Trigger C: Pre-close fractional shock guard at {ny_now.strftime('%H:%M')} ET "
                        f"(sentiment={sentiment_score:.2f}; 50% remainder < $10 -> full exit)"
                    ),
                    details={"trigger": "C_pre_close_full"},
                )
            return DefensiveExitDecision(
                action="PRE_CLOSE_TRIM_50",
                triggered=True,
                reason=(
                    f"Trigger C: Pre-close fractional shock guard at {ny_now.strftime('%H:%M')} ET "
                    f"(sentiment={sentiment_score:.2f}) -> trim 50% before overnight gap risk"
                ),
                details={"trigger": "C_pre_close_trim"},
            )

    return DefensiveExitDecision(
        action="HOLD",
        triggered=False,
        reason="No defensive shock exit trigger active",
    )


def compute_macro_regime_scale(
    vix: float,
    spy_above_sma200: bool | None,
    config: GuardianConfig,
) -> tuple[float, float | None, str]:
    """Compute deterministic position-size scale factor and bear-market portfolio cap.

    - VIX <= vix_scale_mid_threshold (20): 1.00x
    - vix_scale_mid_threshold < VIX <= vix_scale_high_threshold (20-25): 0.65x
    - vix_scale_high_threshold < VIX <= max_vix (25-30): 0.40x
    - SPY < SMA_200 (spy_above_sma200 is False): caps total portfolio exposure to bear_market_max_exposure_pct (35%).
    """
    if not config.enable_macro_regime_scaling:
        return 1.0, None, "Macro regime scaling disabled"

    if not _is_finite(vix) or vix < 0.0:
        vix_scale = config.vix_scale_high_factor
        vix_desc = f"Invalid VIX ({vix}); conservative {vix_scale:.2f}x sizing"
    elif vix > config.vix_scale_high_threshold:
        vix_scale = config.vix_scale_high_factor
        vix_desc = (
            f"Elevated VIX {vix:.2f} > {config.vix_scale_high_threshold:.1f} -> "
            f"{vix_scale:.2f}x position scale"
        )
    elif vix > config.vix_scale_mid_threshold:
        vix_scale = config.vix_scale_mid_factor
        vix_desc = (
            f"Moderate VIX {vix:.2f} > {config.vix_scale_mid_threshold:.1f} -> "
            f"{vix_scale:.2f}x position scale"
        )
    else:
        vix_scale = 1.0
        vix_desc = f"Calm VIX {vix:.2f} <= {config.vix_scale_mid_threshold:.1f} -> 1.00x position scale"

    if spy_above_sma200 is False:
        max_total_exp: float | None = config.bear_market_max_exposure_pct
        spy_desc = f"SPY < SMA_200 bear cap ({max_total_exp:.0%} max portfolio exposure)"
    elif spy_above_sma200 is True:
        max_total_exp = None
        spy_desc = "SPY > SMA_200 bull regime"
    else:
        max_total_exp = None
        spy_desc = "SPY regime unavailable (no bear cap)"

    return vix_scale, max_total_exp, f"{vix_desc}; {spy_desc}"
